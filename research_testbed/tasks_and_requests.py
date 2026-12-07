from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Set

try:
    from research_testbed.agents_and_dag import AgentSpec, DagSpec, default_agents_and_dag
except ModuleNotFoundError:
    from agents_and_dag import AgentSpec, DagSpec, default_agents_and_dag


def _join_with_delimiter(chunks: List[str], delimiter: str = "\n\n") -> str:
    """把多个文本块用分隔符拼接成一个 prompt。"""
    return delimiter.join([c for c in chunks if c is not None and c != ""])


@dataclass(frozen=True)
class RequestSpec:
    """
    一条“请求”(request) 的定义：属于哪个 task、要执行哪个 agent、以及该次输入文本是什么。

    注意：你后续在调度算法里会用到 request-level metadata，这里把它结构化出来。
    """

    task_id: str
    agent_id: str
    dag_node: str
    dag_step: int  # 拓扑层级(1-based)，C/D 同层，H 在第 6 层等

    # SGLang /generate 里我们会使用的输入
    input_text: str

    # KV cache 命名空间：你的要求是 extra_key = agent_id
    extra_key: str

    # 当前 agent 请求的最大生成长度约束（会写入 sampling_params.max_new_tokens）
    agent_max_new_tokens: int = 128

    # 给调度/淘汰算法用的 metadata（当前先放进 custom_labels，等 Module B 之后可迁移为显式 metadata dict）
    metadata: Dict[str, str] = field(default_factory=dict)

    # 调度关键权重：当显存瓶颈/调度冲突发生时，用于打破 FCFS（request-level）。
    critical_weight: float = 1.0

    # Task 到达时间戳（秒）：用于防止饥饿（等待超过 SLA 阈值时强制提权）。
    # 注意：现在先由客户端填入；后续 Module B/C 需要让服务端拿到这个字段。
    task_arrival_time: float = 0.0

    def to_sglang_generate_payload(
        self,
        *,
        sampling_params: Optional[Dict] = None,
        stream: bool = False,
        # baseline 默认 False：不触发 SGLang priority 调度，保持 FCFS 基线更干净。
        use_priority: bool = False,
    ) -> Dict:
        """
        转成对 SGLang server 的 /generate payload。

        当前实现约定（为后续 request-level 调度/淘汰留好接口）：
        - prompt 用 `text`
        - cache namespace 用 `extra_key`
        - request-level 调度字段先塞进 `sampling_params.custom_params`
          （这样这些字段可以在后端的 Req.sampling_params.custom_params 中读取）
        - 可选地把 `critical_weight` 粗略映射为 SGLang 的 `priority`
          （`use_priority=True` 时才会注入该字段）
        """
        if sampling_params is None:
            sampling_params = {"temperature": 0.7, "max_new_tokens": 128}

        # -----------------------------
        # request-level metadata（用于 Module B/C）
        # -----------------------------
        request_custom_params: Dict[str, Any] = {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "dag_node": self.dag_node,
            "dag_step": self.dag_step,
            "critical_weight": self.critical_weight,
            "task_arrival_time": self.task_arrival_time,
            "agent_max_new_tokens": self.agent_max_new_tokens,
        }

        # 如果调用方已经传了 sampling_params.custom_params，就合并。
        existing_custom_params: Dict[str, Any] = {}
        if isinstance(sampling_params.get("custom_params"), dict):
            existing_custom_params = sampling_params["custom_params"]  # type: ignore[assignment]
        merged_custom_params = {**existing_custom_params, **request_custom_params}
        sampling_params = {**sampling_params, "custom_params": merged_custom_params}
        sampling_params["max_new_tokens"] = int(self.agent_max_new_tokens)

        payload = {
            "text": self.input_text,
            "sampling_params": sampling_params,
            "stream": stream,
            "extra_key": self.extra_key,
            # 旧逻辑（默认总是发送 priority），会在服务器未启用 priority 调度时触发 abort：
            # "priority": int(round(self.critical_weight)),
            # 仍保留 metadata 到 custom_labels（主要用于你调试/指标；真正算法建议从 custom_params 读取）
            "custom_labels": self.metadata or None,
        }
        if use_priority:
            # 新逻辑：仅在你明确想启用 priority 调度实验时再发送该字段
            payload["priority"] = int(round(self.critical_weight))
        return payload


class TaskInstance:
    """
    一次 DAG workflow 的“任务实例”(Task)。

    你在 testbed 里会并发创建多个 TaskInstance，每个 TaskInstance 维护：
    - 哪些 agent 节点已完成
    - 每个节点的输出内容（用于拼接后继节点输入）
    - 可就绪(frontier)的 requests 列表
    """

    def __init__(
        self,
        *,
        task_id: str,
        agents: Dict[str, AgentSpec],
        dag: DagSpec,
        user_prompt: str,
        # 同一个 task 的所有 request 默认使用同一个 critical_weight
        critical_weight: float = 1.0,
        # 防饥饿：任务到达时间（Unix 秒）。默认取 TaskInstance 创建时间
        task_arrival_time: Optional[float] = None,
        # Task 完成终点，默认使用 DAG 汇点（你当前拓扑下是 agentJ）。
        terminal_nodes: Optional[Set[str]] = None,
    ):
        self.task_id = task_id
        self.agents = agents
        self.dag = dag
        self.user_prompt = user_prompt

        # -----------------------------
        # Task 级别调度参数（会复制到每个 request）
        # -----------------------------
        self.critical_weight = critical_weight
        self.task_arrival_time = time.time() if task_arrival_time is None else task_arrival_time
        self.task_finish_time: Optional[float] = None

        # 任务执行状态
        self.completed: Set[str] = set()
        self.submitted: Set[str] = set()

        # 缓存每个节点的输出（用于 fan-in 拼接）
        self.outputs: Dict[str, str] = {}

        # 源点（in-degree=0）的集合：这些节点的“输入”直接来自 user_prompt
        self.sources: Set[str] = set()
        for node in self.dag.nodes():
            if len(self.dag.predecessors(node)) == 0:
                self.sources.add(node)

        # 汇点（out-degree = 0）默认作为 Task 完成判定终点。
        inferred_terminal_nodes = {
            n for n in self.dag.nodes() if len(self.dag.successors(n)) == 0
        }
        self.terminal_nodes: Set[str] = (
            inferred_terminal_nodes if terminal_nodes is None else terminal_nodes
        )

    def is_ready(self, node: str) -> bool:
        """该 node 是否满足依赖条件（所有前驱已完成）。"""
        if node in self.completed:
            return False
        if node in self.submitted:
            return False
        preds = self.dag.predecessors(node)
        return all(p in self.completed for p in preds)

    def _build_node_input_text(self, node: str) -> str:
        """
        构造某个 agent 节点的 prompt 输入：

        规则与你的描述一致：
        - 第一个 request（源点节点）: agent sys prompt + unique_tag + user prompt
        - 后续 request: agent sys prompt + unique_tag + 所有直接前置 agent 的输出

        unique_tag 包含 task_id 和 agent_id，确保 system prompt 之后的
        suffix 在 Radix Cache 中永远不会跨 task 命中。
        """
        agent = self.agents[node]
        sys_prompt = agent.system_prompt
        unique_tag = f"[TaskID={self.task_id} Agent={node}]"

        if node in self.sources:
            return _join_with_delimiter([sys_prompt, unique_tag, self.user_prompt])

        preds = self.dag.predecessors(node)
        pred_outputs = [self.outputs[p] for p in preds]
        labeled_pred_outputs = [
            _join_with_delimiter([f"【前置输出来自 {p}】", pred_outputs[i]])
            for i, p in enumerate(preds)
        ]
        return _join_with_delimiter([sys_prompt, unique_tag, _join_with_delimiter(labeled_pred_outputs)])

    def get_ready_requests(self) -> List[RequestSpec]:
        """
        返回当前 TaskInstance 中所有“可就绪”的 requests（不会重复返回已提交/已完成节点）。
        """
        ready: List[RequestSpec] = []

        for node in self.dag.nodes():
            if not self.is_ready(node):
                continue

            agent_id = node  # 在当前实验里 node 名称与 agent_id 一致；如果后续你想拆分，可改这里
            dag_step = self.agents[agent_id].dag_step

            metadata = {
                "task_id": self.task_id,
                "agent_id": agent_id,
                "dag_step": str(dag_step),
                "dag_node": node,
            }

            req = RequestSpec(
                task_id=self.task_id,
                agent_id=agent_id,
                dag_node=node,
                dag_step=dag_step,
                input_text=self._build_node_input_text(node),
                extra_key=self.agents[agent_id].extra_key or agent_id,
                agent_max_new_tokens=self.agents[agent_id].max_new_tokens,
                metadata=metadata,
                critical_weight=self.critical_weight,
                task_arrival_time=self.task_arrival_time,
            )
            ready.append(req)

        return ready

    def mark_submitted(self, node: str) -> None:
        """当一个节点请求已经发给 server 后，把 node 标记为 submitted，避免重复发送。"""
        self.submitted.add(node)

    def mark_completed(self, node: str, output_text: str) -> None:
        """当一个节点生成完成后，记录输出并将其标记为 completed。"""
        self.outputs[node] = output_text
        self.completed.add(node)
        # 发送完成后，允许后续 ready 逻辑通过 completed 判定推进
        if node in self.submitted:
            # 这一行是“可选”的；submitted 仅用于防重复提交
            self.submitted.remove(node)

        # 当所有终点节点都完成，记录 task_finish_time（仅记录第一次）。
        if self.task_finish_time is None and self.terminal_nodes.issubset(self.completed):
            self.task_finish_time = time.time()

    def is_finished(self) -> bool:
        """
        任务是否完成：
        - baseline 推荐用“终点节点是否完成”定义（对你当前 DAG 即 agentJ）。
        - 为兼容旧逻辑，这里不再要求“所有节点 completed”。
        """
        # 旧逻辑（要求全节点完成）：
        # return self.completed.issuperset(set(self.dag.nodes()))
        return self.terminal_nodes.issubset(self.completed)

    def jct_seconds(self) -> Optional[float]:
        """返回 JCT（task_finish_time - task_arrival_time）。若未完成则返回 None。"""
        if self.task_finish_time is None:
            return None
        return self.task_finish_time - self.task_arrival_time


def default_task(
    *,
    task_id: str,
    user_prompt: str,
    dag: Optional[DagSpec] = None,
    agents: Optional[Dict[str, AgentSpec]] = None,
    critical_weight: float = 1.0,
    task_arrival_time: Optional[float] = None,
) -> TaskInstance:
    """快速创建一个默认 DAG + 默认 10 agents 的 TaskInstance。"""
    if agents is None or dag is None:
        default_agents, default_dag = default_agents_and_dag()
        if agents is None:
            agents = default_agents
        if dag is None:
            dag = default_dag

    assert agents is not None and dag is not None
    return TaskInstance(
        task_id=task_id,
        agents=agents,
        dag=dag,
        user_prompt=user_prompt,
        critical_weight=critical_weight,
        task_arrival_time=task_arrival_time,
    )


if __name__ == "__main__":
    # 简单自检：不调用 SGLang，只看 prompt 拼接与 ready requests
    agents, dag = default_agents_and_dag()
    # 给每个 agent 填一个短 system_prompt，方便观察拼接是否正确
    for aid in agents:
        agents[aid] = AgentSpec(agent_id=aid, system_prompt=f"SYS({aid})", dag_step=agents[aid].dag_step)

    t = default_task(
        task_id="t0",
        user_prompt="USER_PROMPT",
        agents=agents,
        dag=dag,
        critical_weight=5.0,
    )
    ready0 = t.get_ready_requests()
    print("ready0:", [(r.agent_id, r.dag_step, r.extra_key) for r in ready0])

    # 假设源点 A 输出 "OUT_A"
    t.mark_submitted("agentA")
    t.mark_completed("agentA", "OUT_A")
    ready1 = t.get_ready_requests()
    print("ready1:", [(r.agent_id, r.dag_step, r.extra_key) for r in ready1])

