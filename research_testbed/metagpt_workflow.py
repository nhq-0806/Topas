"""MetaGPT TeamLeader-routed workflow: 7-node DAG with 4 unique prefix namespaces.

DAG topology (方案1):

    Mike_1 → Alice → Mike_2 → Bob → Mike_3 → Alex → Mike_4

Roles and extra_key mapping:
    Mike_1 / Mike_2 / Mike_3 / Mike_4  →  extra_key = "TeamLeader"
    Alice                               →  extra_key = "ProductManager"
    Bob                                 →  extra_key = "Architect"
    Alex                                →  extra_key = "Engineer"

This models the standard MetaGPT software development flow where TeamLeader
acts as a router between each specialist step:
    PRD (Alice) → System Design (Bob) → Coding (Alex)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from research_testbed.agents_and_dag import AgentSpec, DagSpec

_PROMPTS_DIR = Path(__file__).resolve().parent / "metagpt_prompts"

# DAG node → (role_name used as extra_key, prompt filename, max_new_tokens)
_NODE_SPEC: Dict[str, Tuple[str, str, int]] = {
    "Mike_1": ("TeamLeader", "TeamLeader.txt", 256),
    "Alice":  ("ProductManager", "ProductManager.txt", 512),
    "Mike_2": ("TeamLeader", "TeamLeader.txt", 256),
    "Bob":    ("Architect", "Architect.txt", 512),
    "Mike_3": ("TeamLeader", "TeamLeader.txt", 256),
    "Alex":   ("Engineer", "Engineer.txt", 512),
    "Mike_4": ("TeamLeader", "TeamLeader.txt", 256),
}

_EDGES: Dict[str, list] = {
    "Mike_1": ["Alice"],
    "Alice":  ["Mike_2"],
    "Mike_2": ["Bob"],
    "Bob":    ["Mike_3"],
    "Mike_3": ["Alex"],
    "Alex":   ["Mike_4"],
}

_prompt_cache: Dict[str, str] = {}


def _read_prompt(filename: str) -> str:
    if filename not in _prompt_cache:
        path = _PROMPTS_DIR / filename
        _prompt_cache[filename] = path.read_text(encoding="utf-8").rstrip("\n")
    return _prompt_cache[filename]


def load_system_prompt(agent_id: str, **_kwargs) -> str:
    """Return the system prompt for a MetaGPT DAG node."""
    spec = _NODE_SPEC.get(agent_id)
    if spec is None:
        return ""
    return _read_prompt(spec[1])


def metagpt_agents_and_dag() -> Tuple[Dict[str, AgentSpec], DagSpec]:
    """Build the 7-node MetaGPT DAG and agent specs."""
    dag = DagSpec(dag_id="metagpt", edges=_EDGES)
    dag.validate()

    node_to_step = dag.dag_step_1_based()

    agents: Dict[str, AgentSpec] = {}
    for node_id, (extra_key, prompt_file, max_tokens) in _NODE_SPEC.items():
        agents[node_id] = AgentSpec(
            agent_id=node_id,
            system_prompt=_read_prompt(prompt_file),
            max_new_tokens=max_tokens,
            dag_step=node_to_step.get(node_id, 0),
            extra_key=extra_key,
        )

    return agents, dag


default_agents_and_dag = metagpt_agents_and_dag


if __name__ == "__main__":
    agents, dag = metagpt_agents_and_dag()

    print("=== MetaGPT Workflow DAG ===")
    print(f"Nodes ({len(dag.nodes())}): {dag.nodes()}")
    print(f"Topological order: {dag.topological_order()}")
    print(f"Step layers: {dag.step_layers()}")
    print()

    print("Agent specs:")
    for aid in dag.topological_order():
        a = agents[aid]
        print(
            f"  {aid:<8}  extra_key={a.extra_key:<16}  "
            f"dag_step={a.dag_step}  max_new_tokens={a.max_new_tokens}  "
            f"prompt_len={len(a.system_prompt)} chars"
        )

    unique_keys = set(a.extra_key for a in agents.values())
    print(f"\nUnique extra_key namespaces ({len(unique_keys)}): {sorted(unique_keys)}")
