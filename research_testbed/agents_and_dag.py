from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple


@dataclass(frozen=True)
class AgentSpec:
    """
    A single research "Agent" configuration.

    Note: `system_prompt` is intentionally left blank for now; you will fill it later.
    """

    agent_id: str
    system_prompt: str = ""
    # 每个 agent 的最大生成长度（用于约束 max_new_tokens）
    max_new_tokens: int = 128
    # Topological "layer" index (1-based). For example, if A is a source,
    # then dag_step(A)=1, and nodes whose longest path from sources is length-1
    # receive incrementally larger step values.
    dag_step: int = 0
    # Radix cache namespace key. When multiple DAG nodes share the same
    # system prompt prefix (e.g. MetaGPT TeamLeader appears 4 times),
    # they should share the same extra_key. Defaults to agent_id if empty.
    extra_key: str = ""


@dataclass(frozen=True)
class DagSpec:
    """
    Directed Acyclic Graph (DAG) spec for multi-agent workflows.
    """

    dag_id: str
    # adjacency list: parent -> [child1, child2, ...]
    edges: Dict[str, List[str]]

    def nodes(self) -> List[str]:
        ns: Set[str] = set(self.edges.keys())
        for children in self.edges.values():
            ns.update(children)
        return sorted(ns)

    def successors(self, node: str) -> List[str]:
        return list(self.edges.get(node, []))

    def predecessors(self, node: str) -> List[str]:
        return [p for p, children in self.edges.items() if node in children]

    def validate(self) -> None:
        """
        Validate DAG-ness:
        - all nodes referenced by edges exist (implicitly true in this representation)
        - cycle-free
        """
        # Kahn's algorithm for cycle detection.
        in_deg: Dict[str, int] = {n: 0 for n in self.nodes()}
        for parent, children in self.edges.items():
            for c in children:
                in_deg[c] += 1

        q: List[str] = [n for n, d in in_deg.items() if d == 0]
        visited = 0
        while q:
            cur = q.pop()
            visited += 1
            for nxt in self.successors(cur):
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    q.append(nxt)

        if visited != len(in_deg):
            raise ValueError(f"DagSpec(dag_id={self.dag_id!r}) contains a cycle")

    def topological_order(self) -> List[str]:
        """
        Return one topological ordering of nodes.
        """
        in_deg: Dict[str, int] = {n: 0 for n in self.nodes()}
        for parent, children in self.edges.items():
            for c in children:
                in_deg[c] += 1

        q: List[str] = [n for n, d in in_deg.items() if d == 0]
        order: List[str] = []
        while q:
            cur = q.pop()
            order.append(cur)
            for nxt in self.successors(cur):
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    q.append(nxt)

        if len(order) != len(in_deg):
            # Reuse validate() semantics for clearer errors.
            self.validate()
        return order

    def step_layers(self) -> List[List[str]]:
        """
        Rough "dag_step" layers:
        - layer 0 are sources (in-degree 0)
        - each subsequent layer are nodes whose predecessors are in earlier layers

        This is useful for defining a generic (dag_step -> node/agent) mapping later.
        """
        in_deg: Dict[str, int] = {n: 0 for n in self.nodes()}
        for parent, children in self.edges.items():
            for c in children:
                in_deg[c] += 1

        layers: List[List[str]] = []
        remaining: Set[str] = set(in_deg.keys())
        while remaining:
            cur_layer = sorted([n for n in remaining if in_deg[n] == 0])
            if not cur_layer:
                raise ValueError(f"DagSpec(dag_id={self.dag_id!r}) contains a cycle")
            layers.append(cur_layer)
            for n in cur_layer:
                remaining.remove(n)
                for nxt in self.successors(n):
                    in_deg[nxt] -= 1
        return layers

    def dag_step_1_based(self) -> Dict[str, int]:
        """
        Map each node -> dag_step using topological layer indices (1-based).

        This matches the intuition of "sources are layer 1".
        """
        layers = self.step_layers()
        mapping: Dict[str, int] = {}
        for layer_idx, nodes in enumerate(layers):
            # Convert 0-based layer_idx -> 1-based dag_step
            dag_step = layer_idx + 1
            for n in nodes:
                mapping[n] = dag_step
        return mapping


def load_system_prompt(agent_id: str, *, prompts_dir: str | None = None) -> str:
    """
    Load system prompt for an agent from a txt file.

    File naming convention:
      - {prompts_dir}/{agent_id}.txt
    """
    if prompts_dir is None:
        prompts_dir_path = (
            __import__("pathlib").Path(__file__).resolve().parent / "agent_prompts"
        )
    else:
        prompts_dir_path = __import__("pathlib").Path(prompts_dir)

    prompt_path = prompts_dir_path / f"{agent_id}.txt"
    try:
        content = prompt_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        # Keep the testbed usable even if prompts are not created yet.
        return ""
    # Treat a trailing newline as "not part of prompt".
    return content.rstrip("\n")


def load_agent_max_new_tokens(
    *, config_path: str | None = None, default_value: int = 128
) -> Dict[str, int]:
    """
    从 JSON 配置加载每个 agent 的 max_new_tokens。

    配置文件格式示例：
    {
      "default_max_new_tokens": 128,
      "agent_max_new_tokens": {
        "agentA": 256,
        "agentB": 128
      }
    }
    """
    if config_path is None:
        path = Path(__file__).resolve().parent / "agent_max_new_tokens.json"
    else:
        path = Path(config_path)

    # 默认值：全部 agent 先用同一个长度上限
    base_map: Dict[str, int] = {
        f"agent{letter}": int(default_value)
        for letter in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    }

    if not path.exists():
        return base_map

    data = json.loads(path.read_text(encoding="utf-8"))
    default_from_file = int(data.get("default_max_new_tokens", default_value))
    for k in list(base_map.keys()):
        base_map[k] = default_from_file

    per_agent = data.get("agent_max_new_tokens", {})
    if isinstance(per_agent, dict):
        for agent_id, v in per_agent.items():
            if agent_id in base_map:
                base_map[agent_id] = int(v)
    return base_map


def default_agents_and_dag() -> Tuple[Dict[str, AgentSpec], DagSpec]:
    """
    Create the 10 agents (agentA..agentJ) and the DAG topology:

    A -> B
    B -> C, D
    C -> E
    D -> F
    F -> G
    E -> H, and G -> H
    H -> I
    I -> J
    """

    edges: Dict[str, List[str]] = {
        "agentA": ["agentB"],
        "agentB": ["agentC", "agentD"],
        "agentC": ["agentE"],
        "agentD": ["agentF"],
        "agentF": ["agentG"],
        "agentE": ["agentH"],
        "agentG": ["agentH"],
        "agentH": ["agentI"],
        "agentI": ["agentJ"],
    }

    dag = DagSpec(dag_id="default_dag", edges=edges)
    dag.validate()

    node_to_step = dag.dag_step_1_based()
    agent_to_max_new_tokens = load_agent_max_new_tokens()

    agent_ids = [f"agent{letter}" for letter in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]]
    agents: Dict[str, AgentSpec] = {}
    for agent_id in agent_ids:
        agents[agent_id] = AgentSpec(
            agent_id=agent_id,
            system_prompt=load_system_prompt(agent_id),
            dag_step=node_to_step.get(agent_id, 0),
            max_new_tokens=agent_to_max_new_tokens.get(agent_id, 128),
        )

    return agents, dag


if __name__ == "__main__":
    agents, dag = default_agents_and_dag()
    print("Agents:", sorted(agents.keys()))
    print("Nodes:", dag.nodes())
    print("Topological order:", dag.topological_order())
    print("Step layers:", dag.step_layers())
    print("Dag steps:", {k: v.dag_step for k, v in agents.items()})

