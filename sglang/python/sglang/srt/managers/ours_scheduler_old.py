"""
自适应全局效用调度器 (Ours Scheduler) — v11

目标函数：
    s(r, a, t) = W_topo(a) + γ · Age(r, t)

    R_new(b_a, t) = Σ_{k=1}^{b_a} s(r_{a,k}, a, t)       新准入收益
    R_cont(a, t)  = Σ_{r ∈ running_a} s(r, a, t)          running 持续收益

    C_swap(S_a)   = S_a × kv_bytes_per_token / swap_bandwidth
    C_preempt(a)  = Σ_{r ∈ running_a} len(output_ids_r)   已 decode 废弃

    max_{X, B}  Σ_a [ R_new(b_a, t)  +  x_a · R_cont(a, t) ]
              - λ_in  · Σ_a x_a · (1 − I_in(a)) · C_swap(S_a)
              - λ_out · Σ_a (1 − x_a) · I_running(a)
                          · [ C_preempt(a)  +  C_swap(S_a) ]

    R_cont 的作用：让"保持 running agent 继续 decode"产生正收益，
    不再依赖纯惩罚阻止翻转。若上一轮选了 B 抢占 A（说明 B 的 score
    更高），下一轮保持 B running 的 R_cont(B) ≈ 上轮 R_new(B)，
    而翻回 A 还要额外付 swap + preempt，因此自然不会翻转。

    约束：
        b_a > 0 ⟹ x_a = 1                   (拉新请求必须保护 prefix)
        x_a = 0 ⟹ b_a = 0                   (不保护就不拉新)
        x_a = 1 ∧ b_a = 0 合法               (仅 running_count_a > 0 时)
        Σ_a C_a(b_a) ≤ token_budget          (KV 显存约束)

    隐含动作：
        x_a = 0 且 running_count_a > 0：
            → 抢占 running 请求 (retract → 回 waiting_queue)
            → swap-out system prompt

    求解策略：
        N ≤ 10，枚举 agent 子集 X（最多 2^10 = 1024）；
        b_a=0 始终可以作为求解器的中间选择，但最终 X 会被规范化：
            b_a=0 且 running_count_a=0 的 agent 会被移出 X；
        对每个 X，可选择 greedy 或 knapsack 求解 B。

    与 scheduler 的协议：
        solver 不直接执行 retract 或 set_active_agents。
        它将决策存入 tree_cache._ours_decision，由 scheduler 层执行：
          1. retract agents_to_preempt 的 running 请求
          2. set_active_agents(selected_agents)
          3. PrefillAdder 仅准入 admit_limit 个请求，按 b_by_agent 控制
"""

from __future__ import annotations

import itertools
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)

CLIP_MAX_NEW_TOKENS = int(
    os.environ.get("SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION", "4096")
)


# ============================================================================
# 超参数配置
# ============================================================================

@dataclass
class OursConfig:
    gamma: float = 0.01
    lambda_in: float = 1.0
    lambda_out: float = 1.0
    topo_base: float = 0.0
    topo_scale: float = 1.0
    b_solver: str = "greedy"
    kv_bytes_per_token: float = 262144.0
    swap_bandwidth: float = 15e9

    @classmethod
    def from_env(cls) -> "OursConfig":
        return cls(
            gamma=float(os.environ.get("SGLANG_OURS_GAMMA", "0.01")),
            lambda_in=float(os.environ.get("SGLANG_OURS_LAMBDA_IN", "1.0")),
            lambda_out=float(os.environ.get("SGLANG_OURS_LAMBDA_OUT", "1.0")),
            topo_base=float(os.environ.get("SGLANG_OURS_TOPO_BASE", "0.0")),
            topo_scale=float(os.environ.get("SGLANG_OURS_TOPO_SCALE", "1.0")),
            b_solver=os.environ.get("SGLANG_OURS_B_SOLVER", "greedy").strip().lower(),
            kv_bytes_per_token=float(os.environ.get("SGLANG_OURS_KV_BYTES_PER_TOKEN", "262144.0")),
            swap_bandwidth=float(os.environ.get("SGLANG_OURS_SWAP_BANDWIDTH", "15e9")),
        )


_config: Optional[OursConfig] = None


def _get_config() -> OursConfig:
    global _config
    if _config is None:
        _config = OursConfig.from_env()
        logger.info(
            "[ours] config: gamma=%.4f lambda_in=%.2f lambda_out=%.2f "
            "topo_base=%.2f topo_scale=%.2f b_solver=%s kv_bytes=%.0f swap_bw=%.2e",
            _config.gamma, _config.lambda_in, _config.lambda_out,
            _config.topo_base, _config.topo_scale,
            _config.b_solver,
            _config.kv_bytes_per_token, _config.swap_bandwidth,
        )
    return _config


# ============================================================================
# 请求信息提取
# ============================================================================

def _get_dag_step(req: "Req") -> int:
    custom_params = getattr(req.sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        raw = custom_params.get("dag_step")
        if raw is not None:
            try:
                return int(raw)
            except (TypeError, ValueError):
                pass
    extra_key = str(getattr(req, "extra_key", "") or "")
    if extra_key.startswith("agent") and len(extra_key) > len("agent"):
        suffix = extra_key[len("agent"):]
        if len(suffix) == 1 and suffix.isalpha():
            return ord(suffix.upper()) - ord("A") + 1
    return 0


def _get_task_arrival_time(req: "Req") -> float:
    custom_params = getattr(req.sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        raw = custom_params.get("task_arrival_time")
        if raw is not None:
            try:
                return float(raw)
            except (TypeError, ValueError):
                pass
    return getattr(req.time_stats, "wait_queue_entry_time", 0.0)


def _get_agent_id(req: "Req") -> str:
    return str(getattr(req, "extra_key", "") or "")


def _is_agent_id(aid: str) -> bool:
    return bool(aid)


def _req_token_cost(req: "Req", page_size: int) -> int:
    fill_len = len(getattr(req, "fill_ids", []))
    prefix_len = len(getattr(req, "prefix_indices", []))
    extend = fill_len - prefix_len if fill_len > prefix_len else 0
    if extend <= 0:
        extend = len(getattr(req, "origin_input_ids", []))
    paged_extend = -(-extend // page_size) * page_size if page_size > 1 else extend
    max_new = min(
        getattr(req.sampling_params, "max_new_tokens", 0),
        CLIP_MAX_NEW_TOKENS,
    )
    return paged_extend + max_new


def _running_req_future_offset(req: "Req", new_token_ratio: float) -> int:
    remaining = min(
        req.sampling_params.max_new_tokens - len(req.output_ids),
        CLIP_MAX_NEW_TOKENS,
    )
    return int(max(0, remaining) * new_token_ratio)


def _running_req_retract_release(req: "Req", seq_len: int, page_size: int) -> int:
    """Estimate GPU KV tokens released by ScheduleBatch.release_req().

    release_req keeps the cached prefix in the radix tree and frees the
    uncached suffix [last_uncached_pos, seq_len). Prefix release is modeled
    separately as active-prefix swap-out credit.
    """
    prefix_len = len(getattr(req, "prefix_indices", []))
    if page_size > 1:
        last_uncached_pos = (prefix_len // page_size) * page_size
    else:
        last_uncached_pos = prefix_len
    return max(0, int(seq_len) - last_uncached_pos)


# ============================================================================
# 求解器核心
# ============================================================================

@dataclass
class OursDecision:
    """求解器输出 — scheduler 通过 tree_cache._ours_decision 读取"""
    selected_agents: List[str] = field(default_factory=list)
    b_by_agent: Dict[str, int] = field(default_factory=dict)
    ordered_reqs: List[Any] = field(default_factory=list)
    agents_to_preempt: Set[str] = field(default_factory=set)
    admit_limit: int = 0
    best_utility: float = 0.0
    swap_penalty: float = 0.0
    lost_progress_penalty: float = 0.0
    r_cont_reward: float = 0.0
    candidates_evaluated: int = 0
    effective_budget: int = 0
    reused: bool = False


@dataclass
class _OursSolverSnapshot:
    """用于 no-op 决策缓存的轻量状态快照。

    ours 会在 waiting queue 非空时被 SGLang 的 decode tick 高频调用。
    如果上一次求解结果是不准入、不抢占（admit_limit=0 且 preempt=[]），
    且队列 / running / budget 在短时间内没有发生关键变化，就没有必要
    每个 token 都重新枚举 X、B。
    """
    waiting_sig: Tuple[Tuple[str, int], ...]
    running_sig: Tuple[Tuple[str, int], ...]
    current_active: Tuple[str, ...]
    token_budget: int
    timestamp: float


# no-op 决策最短复用时间。到期后即使状态没变也会重新求解，
# 让 Age/gamma 有机会推动长期等待请求触发抢占或准入。
_NOOP_REUSE_SEC = float(os.environ.get("SGLANG_OURS_NOOP_REUSE_SEC", "0.5"))

# budget 小幅波动通常只是 decode 逐 token 消耗/释放造成的，不值得每 tick
# 重新求解；超过该阈值认为内存状态显著变化，需要重算。
_NOOP_BUDGET_DELTA_TOKENS = int(
    os.environ.get("SGLANG_OURS_NOOP_BUDGET_DELTA_TOKENS", "512")
)


def _build_solver_snapshot(
    waiting_queue: List["Req"],
    running_batch: Optional["ScheduleBatch"],
    tree_cache: "BasePrefixCache",
    token_budget: Optional[int],
    now: float,
) -> _OursSolverSnapshot:
    """构造事件驱动重算所需的状态签名。

    waiting_sig 使用 (agent_id, rid) 捕获“是否有新请求/请求是否被消费”；
    running_sig 使用 (agent_id, rid) 捕获“running 请求集合是否变化”。
    注意这里故意不放 output_len，否则每 decode 一个 token 都会触发重算。
    """
    waiting_sig = tuple(
        sorted(
            (
                _get_agent_id(req),
                int(getattr(req, "rid", 0) if str(getattr(req, "rid", "")).isdigit() else hash(getattr(req, "rid", ""))),
            )
            for req in waiting_queue
        )
    )
    running_items = []
    if running_batch is not None and not running_batch.is_empty():
        for req in running_batch.reqs:
            rid = getattr(req, "rid", "")
            running_items.append(
                (
                    _get_agent_id(req),
                    int(rid) if str(rid).isdigit() else hash(rid),
                )
            )
    running_sig = tuple(sorted(running_items))
    current_active = tuple(sorted(getattr(tree_cache, "_active_agents", set())))
    return _OursSolverSnapshot(
        waiting_sig=waiting_sig,
        running_sig=running_sig,
        current_active=current_active,
        token_budget=int(token_budget or 0),
        timestamp=now,
    )


def _can_reuse_noop_decision(
    previous_decision: Optional[OursDecision],
    previous_snapshot: Optional[_OursSolverSnapshot],
    current_snapshot: _OursSolverSnapshot,
    now: float,
) -> bool:
    """判断是否可以复用上一次 no-op 决策。

    只复用“什么都不做”的决策：admit_limit=0 且没有 preempt。
    一旦有新请求、running 集合变化、active set 变化、budget 大幅变化，
    或冷却时间到期，就重新求解。
    """
    if previous_decision is None or previous_snapshot is None:
        return False
    if previous_decision.admit_limit != 0 or previous_decision.agents_to_preempt:
        return False
    if now - previous_snapshot.timestamp >= _NOOP_REUSE_SEC:
        return False
    if previous_snapshot.waiting_sig != current_snapshot.waiting_sig:
        return False
    if previous_snapshot.running_sig != current_snapshot.running_sig:
        return False
    if previous_snapshot.current_active != current_snapshot.current_active:
        return False
    if abs(previous_snapshot.token_budget - current_snapshot.token_budget) >= _NOOP_BUDGET_DELTA_TOKENS:
        return False
    return True


def _solve_b_for_subset(
    x_subset: Tuple[str, ...],
    agent_sorted_reqs: Dict[str, List[Tuple[float, int, int, "Req"]]],
    token_budget: int,
    activated_agents: Set[str],
) -> Tuple[Dict[str, int], float]:
    """
    给定选中的 agent 子集 X，在 token_budget 约束下求最优 B。

    b_a=0 始终合法，即使该 agent 当前有 waiting 请求。这表示只保留
    prefix/running，不在本轮准入该 agent 的新请求。

    当前实现是 prefix-aware 贪心近似：每轮只考虑每个 agent 的“下一个”
    waiting 请求，选择 score 最高且能放进预算的那个。这样保证 b_a 表示
    每个 agent 队列的前缀长度，不会跳过老请求选择后面的请求。

    cost 选择：activated agent 的所有请求共享 system prompt prefix，
    PrefillAdder 会 prefix match，extend ≈ fill_len - s_a，
    因此全部请求使用 cached_cost。
    """
    remaining_budget = token_budget
    b_dict: Dict[str, int] = {aid: 0 for aid in x_subset}
    total_r = 0.0

    while True:
        best_candidate: Optional[Tuple[float, int, str]] = None
        for aid in x_subset:
            idx = b_dict[aid]
            reqs = agent_sorted_reqs.get(aid, [])
            if idx >= len(reqs):
                continue
            score_k, raw_k, cached_k, _req_k = reqs[idx]
            # 同一 activated agent 的所有请求共享 system prompt prefix，
            # PrefillAdder 的 init_next_round_input 会重新做 prefix match，
            # 实际 extend ≈ fill_len - s_a，所以全部使用 cached_cost。
            cost_k = cached_k if aid in activated_agents else raw_k
            if cost_k > remaining_budget:
                continue
            if best_candidate is None or score_k > best_candidate[0]:
                best_candidate = (score_k, cost_k, aid)

        if best_candidate is None:
            break

        score_k, cost_k, aid = best_candidate
        remaining_budget -= cost_k
        b_dict[aid] += 1
        total_r += score_k

    return b_dict, total_r


def _solve_b_for_subset_knapsack(
    x_subset: Tuple[str, ...],
    agent_sorted_reqs: Dict[str, List[Tuple[float, int, int, "Req"]]],
    token_budget: int,
    activated_agents: Set[str],
) -> Tuple[Dict[str, int], float]:
    """
    给定 X 后精确求解 B 的 prefix-knapsack 版本。

    对每个 agent 只能选择前 b 个 waiting 请求，因此每个 agent 的可选项
    是 b=0..len(queue) 的前缀。DP 在 token_budget 约束下选择每个 agent
    的 b，使总 score 最大。该最优性只针对当前 solver 的 cost/value 模型，
    不等价于完整运行时的全局最优。
    """
    budget = max(0, int(token_budget))
    options_by_agent: Dict[str, List[Tuple[int, float, int]]] = {}

    for aid in x_subset:
        options = [(0, 0.0, 0)]
        total_cost = 0
        total_value = 0.0
        for idx, (score_k, raw_k, cached_k, _req_k) in enumerate(
            agent_sorted_reqs.get(aid, [])
        ):
            cost_k = cached_k if aid in activated_agents else raw_k
            total_cost += cost_k
            total_value += score_k
            if total_cost <= budget:
                options.append((idx + 1, total_value, total_cost))
        options_by_agent[aid] = options

    # cost -> (value, b_dict). Sparse DP avoids allocating a dense table when
    # budget temporarily grows after preemption release credit.
    states: Dict[int, Tuple[float, Dict[str, int]]] = {0: (0.0, {})}
    for aid in x_subset:
        next_states: Dict[int, Tuple[float, Dict[str, int]]] = {}
        for used_cost, (used_value, used_b) in states.items():
            for b, value, cost in options_by_agent.get(aid, [(0, 0.0, 0)]):
                new_cost = used_cost + cost
                if new_cost > budget:
                    continue
                new_value = used_value + value
                prev = next_states.get(new_cost)
                if prev is None or new_value > prev[0]:
                    new_b = dict(used_b)
                    new_b[aid] = b
                    next_states[new_cost] = (new_value, new_b)
        states = next_states

    if not states:
        return {aid: 0 for aid in x_subset}, 0.0

    _best_cost, (best_value, best_b) = max(
        states.items(),
        key=lambda item: (item[1][0], -item[0]),
    )
    for aid in x_subset:
        best_b.setdefault(aid, 0)
    return best_b, best_value


def _solve_b_for_subset_by_config(
    cfg: OursConfig,
    x_subset: Tuple[str, ...],
    agent_sorted_reqs: Dict[str, List[Tuple[float, int, int, "Req"]]],
    token_budget: int,
    activated_agents: Set[str],
) -> Tuple[Dict[str, int], float]:
    if cfg.b_solver == "knapsack":
        return _solve_b_for_subset_knapsack(
            x_subset, agent_sorted_reqs, token_budget, activated_agents
        )
    if cfg.b_solver != "greedy":
        logger.warning(
            "[ours] unknown SGLANG_OURS_B_SOLVER=%s, falling back to greedy",
            cfg.b_solver,
        )
    return _solve_b_for_subset(
        x_subset, agent_sorted_reqs, token_budget, activated_agents
    )


def _normalize_x_b(
    x_set: Set[str],
    b_dict: Dict[str, int],
    running_agents: Dict[str, int],
) -> Tuple[Set[str], Dict[str, int]]:
    """Enforce x_a=1,b_a=0 only when the agent has running requests."""
    normalized_x = {
        aid
        for aid in x_set
        if b_dict.get(aid, 0) > 0 or running_agents.get(aid, 0) > 0
    }
    normalized_b = {
        aid: b
        for aid, b in b_dict.items()
        if aid in normalized_x or b > 0
    }
    return normalized_x, normalized_b


def solve_utility(
    waiting_queue: List["Req"],
    running_batch: Optional["ScheduleBatch"],
    tree_cache: "BasePrefixCache",
    token_budget: Optional[int],
    new_token_ratio: float,
    page_size: int,
    now: float,
) -> OursDecision:
    cfg = _get_config()

    if not waiting_queue and (running_batch is None or running_batch.is_empty()):
        return OursDecision()

    # ── Step 1: 聚合 waiting_queue 中的 agent ──
    # 普通请求（没有 extra_key 或不是 agent*）不参与 prefix residency 求解，
    # 但必须给 PrefillAdder 准入配额，否则 server warmup / 普通 /generate
    # 请求会被 admit_limit=0 卡住。
    agent_queues: Dict[str, List["Req"]] = defaultdict(list)
    non_agent_reqs: List["Req"] = []
    for req in waiting_queue:
        aid = _get_agent_id(req)
        if _is_agent_id(aid):
            agent_queues[aid].append(req)
        else:
            non_agent_reqs.append(req)

    # ── Step 2: 收集所有相关 agent（waiting + running + current_active） ──
    running_agents: Dict[str, int] = defaultdict(int)
    if running_batch is not None and not running_batch.is_empty():
        for req in running_batch.reqs:
            aid = _get_agent_id(req)
            if _is_agent_id(aid):
                running_agents[aid] += 1

    sys_len_map = getattr(tree_cache, "_agent_sys_prompt_len", {})
    current_active: Set[str] = set(getattr(tree_cache, "_active_agents", set()))

    all_agents = set(agent_queues.keys()) | set(running_agents.keys()) | current_active
    all_agents.discard("")
    if not all_agents:
        ordered_non_agent = sorted(
            non_agent_reqs, key=lambda r: _get_task_arrival_time(r)
        )
        return OursDecision(
            selected_agents=sorted(current_active),
            b_by_agent={"": len(ordered_non_agent)} if ordered_non_agent else {},
            ordered_reqs=ordered_non_agent,
            agents_to_preempt=set(),
            admit_limit=len(ordered_non_agent),
            best_utility=0.0,
            candidates_evaluated=0,
            effective_budget=(token_budget or 0),
        )

    agent_ids = sorted(all_agents)
    agent_sys_len: Dict[str, int] = {}
    for aid in agent_ids:
        agent_sys_len[aid] = int(sys_len_map.get(aid, 0))

    agent_in_cache: Dict[str, bool] = {}
    is_resident_fn = getattr(tree_cache, "is_agent_resident", None)
    for aid in agent_ids:
        if is_resident_fn is not None:
            agent_in_cache[aid] = is_resident_fn(aid)
        else:
            s_a = agent_sys_len[aid]
            matched = any(
                len(getattr(r, "prefix_indices", [])) >= s_a
                for r in agent_queues.get(aid, [])
            ) if s_a > 0 else True
            agent_in_cache[aid] = matched

    # ── Step 3: R_cont / C_preempt / 抢占释放信用 ──
    # R_cont(a): running 请求的持续价值，使用和 waiting 相同的 score 函数
    #   s(r, a, t) = W_topo(a) + γ · Age(r, t)
    # 让"保持 running"产生正收益，与"准入 waiting"可比，天然抑制翻转。
    #
    # C_preempt(a): Σ decode_steps，被抢占请求已产出的 token 将废弃。
    agent_r_cont: Dict[str, float] = defaultdict(float)
    agent_c_preempt: Dict[str, float] = defaultdict(float)
    agent_running_future_offset: Dict[str, int] = defaultdict(int)
    agent_retract_release_tokens: Dict[str, int] = defaultdict(int)
    if running_batch is not None and not running_batch.is_empty():
        seq_lens_cpu = getattr(running_batch, "seq_lens_cpu", None)
        for i, req in enumerate(running_batch.reqs):
            aid = _get_agent_id(req)
            if not _is_agent_id(aid):
                continue
            # R_cont: 与 waiting 请求同一个 score 函数
            age = max(0.0, now - _get_task_arrival_time(req))
            req_dag_step = _get_dag_step(req)
            req_w_topo = cfg.topo_base + cfg.topo_scale * req_dag_step
            agent_r_cont[aid] += req_w_topo + cfg.gamma * age

            # C_preempt: 已 decode 的 output token 数
            decode_steps = len(getattr(req, "output_ids", []))
            agent_c_preempt[aid] += float(decode_steps)

            agent_running_future_offset[aid] += _running_req_future_offset(
                req, new_token_ratio
            )
            if seq_lens_cpu is not None:
                seq_len = int(seq_lens_cpu[i])
            else:
                seq_len = len(getattr(req, "origin_input_ids", [])) + len(
                    getattr(req, "output_ids", [])
                )
            agent_retract_release_tokens[aid] += _running_req_retract_release(
                req, seq_len, page_size
            )

    # ── Step 4: 对 waiting 请求排序并计算 cost ──
    # w_topo 改为 per-request：同一 extra_key 下不同 dag_step 的请求
    # （如 TeamLeader 在 step 0/2/4/6 出现）获得各自的 topo 权重，
    # 使 cross-agent 的 greedy/knapsack 比较能正确反映 stage 进度。
    # agent_w_topo 取 queue 内 max(dag_step)，用于 Step 9 的 agent 排序。
    agent_sorted_reqs: Dict[str, List[Tuple[float, int, int, "Req"]]] = {}
    agent_w_topo: Dict[str, float] = {}
    for aid in agent_ids:
        reqs = agent_queues.get(aid, [])
        if reqs:
            max_dag_step = max(_get_dag_step(r) for r in reqs)
        elif running_agents.get(aid, 0) > 0:
            max_dag_step = 0
        else:
            max_dag_step = 0
        agent_w_topo[aid] = cfg.topo_base + cfg.topo_scale * max_dag_step

        if not reqs:
            agent_sorted_reqs[aid] = []
            continue

        s_a = agent_sys_len.get(aid, 0)
        reqs_sorted = sorted(reqs, key=lambda r: _get_task_arrival_time(r))

        quads: List[Tuple[float, int, int, "Req"]] = []
        for r in reqs_sorted:
            age = max(0.0, now - _get_task_arrival_time(r))
            req_w_topo = cfg.topo_base + cfg.topo_scale * _get_dag_step(r)
            score = req_w_topo + cfg.gamma * age
            raw_cost = _req_token_cost(r, page_size)
            fill_len = len(getattr(r, "fill_ids", []))
            cached_extend = max(0, fill_len - s_a)
            paged_cached = (
                -(-cached_extend // page_size) * page_size
                if page_size > 1 else cached_extend
            )
            max_new = min(
                getattr(r.sampling_params, "max_new_tokens", 0),
                CLIP_MAX_NEW_TOKENS,
            )
            cached_cost = paged_cached + max_new
            quads.append((score, raw_cost, cached_cost, r))
        agent_sorted_reqs[aid] = quads

    # ── Step 5: C_swap ──
    agent_c_swap: Dict[str, float] = {}
    for aid in agent_ids:
        s_a = agent_sys_len[aid]
        if cfg.swap_bandwidth > 0:
            agent_c_swap[aid] = s_a * cfg.kv_bytes_per_token / cfg.swap_bandwidth
        else:
            agent_c_swap[aid] = 0.0

    # ── Step 6: effective_budget ──
    running_offset = sum(agent_running_future_offset.values())

    effective_budget = (token_budget or 0) - running_offset
    if effective_budget < 0:
        effective_budget = 0

    # ── Step 7: 枚举 X，求解 B ──
    best_utility = float("-inf")
    best_x: Set[str] = set()
    best_b: Dict[str, int] = {}
    candidates_evaluated = 0

    agents_with_waiting = [a for a in agent_ids if agent_sorted_reqs.get(a)]
    agents_only_running = [a for a in agent_ids if a not in agents_with_waiting and running_agents.get(a, 0) > 0]

    for subset_size in range(0, len(agents_with_waiting) + 1):
        for w_subset in itertools.combinations(agents_with_waiting, subset_size):
            for r_include_count in range(len(agents_only_running) + 1):
                for r_subset in itertools.combinations(agents_only_running, r_include_count):
                    x_subset = w_subset + r_subset
                    if not x_subset:
                        continue
                    candidates_evaluated += 1

                    x_set_local = set(x_subset)
                    # total_protect: token budget 中需要为新保护 prefix 扣除的量。
                    # 只有已在 current_active 中的 agent 的 prefix 不占额外
                    # budget（它们已经不在 evictable_size 里）。
                    # 其余被选入 X 的 agent（无论 prefix 在 cache 还是需 swap-in），
                    # 其 prefix tokens 都会从 evictable 转移到 protected，
                    # 或者需要新分配，必须从 budget 中扣除。
                    total_protect = sum(
                        agent_sys_len.get(a, 0)
                        for a in x_subset
                        if a not in current_active
                    )
                    preempt_agents = {
                        a
                        for a in agent_ids
                        if a not in x_set_local and running_agents.get(a, 0) > 0
                    }
                    total_release = sum(
                        agent_sys_len.get(a, 0)
                        for a in current_active
                        if a not in x_set_local and agent_in_cache.get(a, False)
                    )
                    preempt_future_credit = sum(
                        agent_running_future_offset.get(a, 0)
                        for a in preempt_agents
                    )
                    preempt_kv_credit = sum(
                        agent_retract_release_tokens.get(a, 0)
                        for a in preempt_agents
                    )
                    budget_for_x = (
                        effective_budget
                        + preempt_future_credit
                        + preempt_kv_credit
                        + total_release
                        - total_protect
                    )

                    if w_subset:
                        b_dict, total_r = _solve_b_for_subset_by_config(
                            cfg,
                            w_subset, agent_sorted_reqs, max(0, budget_for_x),
                            activated_agents=x_set_local,
                        )
                    else:
                        b_dict = {}
                        total_r = 0.0

                    for aid in r_subset:
                        b_dict[aid] = 0

                    decision_x_set, decision_b = _normalize_x_b(
                        x_set_local, b_dict, running_agents
                    )

                    # R_cont: 被选中 agent 的 running 请求继续 decode 的价值
                    r_cont = sum(
                        agent_r_cont.get(a, 0.0) for a in decision_x_set
                    )

                    # λ_in · swap-in 代价（prefix 不在 GPU 的 agent）
                    swap_pen = 0.0
                    for aid in decision_x_set:
                        if not agent_in_cache.get(aid, True):
                            swap_pen += cfg.lambda_in * agent_c_swap.get(aid, 0.0)

                    # λ_out · [C_preempt + C_swap_out]（被移出 X 的 running agent）
                    lost_pen = 0.0
                    for aid in agent_ids:
                        if aid not in decision_x_set and running_agents.get(aid, 0) > 0:
                            preempt_cost = agent_c_preempt.get(aid, 0.0)
                            swap_out_cost = agent_c_swap.get(aid, 0.0)
                            lost_pen += cfg.lambda_out * (preempt_cost + swap_out_cost)

                    utility = total_r + r_cont - swap_pen - lost_pen

                    if utility > best_utility:
                        best_utility = utility
                        best_x = decision_x_set
                        best_b = dict(decision_b)

    # ── Step 8: fallback ──
    if best_utility == float("-inf"):
        ordered_non_agent = sorted(
            non_agent_reqs, key=lambda r: _get_task_arrival_time(r)
        )
        fallback_order = sorted(
            [r for r in waiting_queue if id(r) not in {id(x) for x in ordered_non_agent}],
            key=lambda r: _get_task_arrival_time(r),
        )
        return OursDecision(
            selected_agents=sorted(current_active),
            b_by_agent={"": len(ordered_non_agent)} if ordered_non_agent else {},
            ordered_reqs=ordered_non_agent + fallback_order,
            agents_to_preempt=set(),
            admit_limit=len(ordered_non_agent),
            best_utility=0.0,
            candidates_evaluated=candidates_evaluated,
            effective_budget=effective_budget,
        )

    # ── Step 9: 构建输出 ──
    agents_to_preempt: Set[str] = set()
    for aid in agent_ids:
        if aid not in best_x and running_agents.get(aid, 0) > 0:
            agents_to_preempt.add(aid)

    selected_reqs: List["Req"] = []
    for aid in sorted(best_x, key=lambda a: -agent_w_topo.get(a, 0)):
        b = best_b.get(aid, 0)
        quads = agent_sorted_reqs.get(aid, [])
        for k in range(min(b, len(quads))):
            selected_reqs.append(quads[k][3])

    ordered_non_agent = sorted(
        non_agent_reqs, key=lambda r: _get_task_arrival_time(r)
    )
    selected_reqs = ordered_non_agent + selected_reqs

    selected_set = set(id(r) for r in selected_reqs)
    remaining = [r for r in waiting_queue if id(r) not in selected_set]
    ordered = selected_reqs + remaining

    if ordered_non_agent:
        best_b[""] = len(ordered_non_agent)
    agent_admit_count = sum(best_b.get(a, 0) for a in best_x)
    admit_limit = len(ordered_non_agent) + agent_admit_count

    # 如果本轮没有任何 agent 新请求要准入，就不应为了“改变 X”而抢占
    # running 请求。否则会出现 preempt 但 admit_limit=0 的抖动：只有损失
    # running progress，没有当前收益。此时保持 current_active，等待后续事件
    # 或 no-op 冷却时间到期后再重新求解。
    selected_agents_for_decision = best_x
    if agent_admit_count == 0:
        agents_to_preempt = set()
        selected_agents_for_decision = set(current_active)

    swap_total = 0.0
    for aid in selected_agents_for_decision:
        if not agent_in_cache.get(aid, True):
            swap_total += cfg.lambda_in * agent_c_swap.get(aid, 0.0)
    lost_total = 0.0
    for aid in agent_ids:
        if aid not in selected_agents_for_decision and running_agents.get(aid, 0) > 0:
            preempt_cost = agent_c_preempt.get(aid, 0.0)
            swap_out_cost = agent_c_swap.get(aid, 0.0)
            lost_total += cfg.lambda_out * (preempt_cost + swap_out_cost)
    r_cont_total = sum(
        agent_r_cont.get(a, 0.0) for a in selected_agents_for_decision
    )

    return OursDecision(
        selected_agents=sorted(selected_agents_for_decision),
        b_by_agent=best_b,
        ordered_reqs=ordered,
        agents_to_preempt=agents_to_preempt,
        admit_limit=admit_limit,
        best_utility=best_utility,
        swap_penalty=swap_total,
        lost_progress_penalty=lost_total,
        r_cont_reward=r_cont_total,
        candidates_evaluated=candidates_evaluated,
        effective_budget=effective_budget,
    )


# ============================================================================
# 对外接口
# ============================================================================

_log_counter = 0
_LOG_INTERVAL = 50
_CODE_VERSION_PRINTED = False
_log_file = None

_OURS_LOG_PATH = os.environ.get(
    "SGLANG_OURS_LOG_PATH",
    os.path.join(os.path.dirname(__file__), "ours_solver.log"),
)


def _format_ours_config_log_line() -> str:
    """Format active ours hyperparameters for solver log files."""
    cfg = _get_config()
    return (
        f"[ours] config: "
        f"GAMMA={cfg.gamma} "
        f"LAMBDA_IN={cfg.lambda_in} "
        f"LAMBDA_OUT={cfg.lambda_out} "
        f"TOPO_BASE={cfg.topo_base} "
        f"TOPO_SCALE={cfg.topo_scale} "
        f"B_SOLVER={cfg.b_solver} "
        f"NOOP_REUSE_SEC={_NOOP_REUSE_SEC} "
        f"KV_BYTES_PER_TOKEN={cfg.kv_bytes_per_token:g} "
        f"SWAP_BANDWIDTH={cfg.swap_bandwidth:g}"
    )


def _get_log_file():
    global _log_file
    if _log_file is None:
        _log_file = open(_OURS_LOG_PATH, "a", buffering=1)
    return _log_file


def sort_waiting_queue_by_ours(
    *,
    waiting_queue: List["Req"],
    tree_cache: "BasePrefixCache",
    running_batch: Optional["ScheduleBatch"],
    token_budget: Optional[int],
    new_token_ratio: float,
    page_size: int,
    temporary_deprioritized: Set[int],
) -> None:
    """
    ours 调度主入口（由 schedule_policy.py 调用）：

    1. 调用 solve_utility 求解 (X, B, preempt)
    2. 将决策存入 tree_cache._ours_decision（scheduler 层执行）
    3. 按决策结果对 waiting_queue 原地排序
    """
    global _log_counter, _CODE_VERSION_PRINTED
    if not _CODE_VERSION_PRINTED:
        _CODE_VERSION_PRINTED = True
        log_file = _get_log_file()
        log_file.write(
            f"[ours] === session start {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n"
        )
        config_line = _format_ours_config_log_line()
        log_file.write(config_line + "\n")
        logger.info("[ours] ours_scheduler v10 loaded, log -> %s", _OURS_LOG_PATH)
        logger.info(config_line)
    now = time.perf_counter()

    # ── 事件驱动 / 冷却式求解 ─────────────────────────────────────────────
    # SGLang 会在 waiting_queue 非空时很频繁地进入 get_new_batch_prefill；
    # 在 ours 模式下这可能达到“每 decode 一个 token 调一次”。如果上一轮
    # solver 已经明确给出 no-op（不准入、不抢占），且队列/running/budget
    # 没有发生关键变化，则短时间内复用该决策，避免重复枚举和刷日志。
    current_snapshot = _build_solver_snapshot(
        waiting_queue=waiting_queue,
        running_batch=running_batch,
        tree_cache=tree_cache,
        token_budget=token_budget,
        now=now,
    )
    previous_decision = getattr(tree_cache, "_ours_last_decision", None)
    previous_snapshot = getattr(tree_cache, "_ours_last_snapshot", None)
    if _can_reuse_noop_decision(
        previous_decision, previous_snapshot, current_snapshot, now
    ):
        previous_decision.reused = True
        tree_cache._ours_decision = previous_decision
        return

    decision = solve_utility(
        waiting_queue=waiting_queue,
        running_batch=running_batch,
        tree_cache=tree_cache,
        token_budget=token_budget,
        new_token_ratio=new_token_ratio,
        page_size=page_size,
        now=now,
    )

    # 将决策存入 tree_cache，由 scheduler 层读取并执行 retract + set_active_agents
    decision.reused = False
    tree_cache._ours_decision = decision
    tree_cache._ours_last_decision = decision
    tree_cache._ours_last_snapshot = current_snapshot

    # 原地排序 waiting_queue
    if decision.ordered_reqs:
        order_map = {id(r): i for i, r in enumerate(decision.ordered_reqs)}
        waiting_queue.sort(
            key=lambda r: order_map.get(id(r), len(order_map))
        )

    # 日志
    _log_counter += 1
    agent_q_lens = {}
    for r in waiting_queue:
        aid = str(getattr(r, "extra_key", "") or "")
        agent_q_lens[aid] = agent_q_lens.get(aid, 0) + 1
    running_info = {}
    if running_batch is not None and not running_batch.is_empty():
        for r in running_batch.reqs:
            aid = str(getattr(r, "extra_key", "") or "")
            running_info[aid] = running_info.get(aid, 0) + 1

    msg = (
        f"[ours] round={_log_counter} t={now:.3f} "
        f"X={decision.selected_agents} "
        f"B={decision.b_by_agent} preempt={sorted(decision.agents_to_preempt)} "
        f"admit_limit={decision.admit_limit} "
        f"utility={decision.best_utility:.4f} "
        f"r_cont={decision.r_cont_reward:.4f} "
        f"swap_pen={decision.swap_penalty:.4f} "
        f"lost_pen={decision.lost_progress_penalty:.4f} "
        f"budget={token_budget} eff_budget={decision.effective_budget} "
        f"queue={agent_q_lens} running={running_info} "
        f"candidates={decision.candidates_evaluated} reused={decision.reused}"
    )
    _get_log_file().write(msg + "\n")
    if _log_counter <= 20 or _log_counter % _LOG_INTERVAL == 0:
        logger.info(msg)
