"""Shared TOPAS workflow metadata helpers for experiment runners."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence


def linear_successors(nodes: Sequence[str]) -> Dict[str, List[str]]:
    """Build a successor map for a linear workflow."""
    ordered = list(nodes)
    return {
        node: ([ordered[index + 1]] if index + 1 < len(ordered) else [])
        for index, node in enumerate(ordered)
    }


def validate_workflow(
    nodes: Sequence[str],
    successors_by_node: Mapping[str, Sequence[str]],
    prefix_by_node: Mapping[str, str],
) -> List[List[str]]:
    """Validate node/prefix bindings and return deterministic Kahn layers."""
    ordered_nodes = list(nodes)
    node_set = set(ordered_nodes)
    if len(node_set) != len(ordered_nodes):
        raise ValueError("workflow contains duplicate node IDs")
    if not node_set:
        raise ValueError("workflow must contain at least one node")

    missing_prefixes = sorted(
        node for node in ordered_nodes if not str(prefix_by_node.get(node, "")).strip()
    )
    if missing_prefixes:
        raise ValueError(
            f"workflow nodes missing prefix identities: {missing_prefixes}"
        )

    normalized: Dict[str, List[str]] = {}
    for node in ordered_nodes:
        children = list(successors_by_node.get(node, []))
        if len(set(children)) != len(children):
            raise ValueError(f"workflow node {node} contains duplicate successors")
        unknown = sorted(child for child in children if child not in node_set)
        if unknown:
            raise ValueError(f"workflow node {node} references unknown nodes: {unknown}")
        normalized[node] = sorted(children)

    unknown_sources = sorted(set(successors_by_node) - node_set)
    if unknown_sources:
        raise ValueError(f"workflow contains unknown source nodes: {unknown_sources}")

    in_degree = {node: 0 for node in ordered_nodes}
    for children in normalized.values():
        for child in children:
            in_degree[child] += 1

    remaining = set(ordered_nodes)
    layers: List[List[str]] = []
    while remaining:
        layer = sorted(node for node in remaining if in_degree[node] == 0)
        if not layer:
            raise ValueError("workflow topology contains a cycle")
        layers.append(layer)
        for node in layer:
            remaining.remove(node)
            for child in normalized[node]:
                in_degree[child] -= 1
    return layers


def workflow_successors(
    node_id: str,
    successors_by_node: Mapping[str, Sequence[str]],
    prefix_by_node: Mapping[str, str],
) -> List[Dict[str, str]]:
    """Return structured successor bindings consumed by TOPAS."""
    bindings: List[Dict[str, str]] = []
    for successor in successors_by_node.get(node_id, []):
        prefix_id = str(prefix_by_node.get(successor, "")).strip()
        if not prefix_id:
            raise ValueError(f"successor {successor} has no prefix identity")
        bindings.append({"node_id": successor, "extra_key": prefix_id})
    return bindings


def legacy_next_agent(
    successor_bindings: Sequence[Mapping[str, str]],
) -> Optional[str]:
    """Return the legacy comma-separated successor field."""
    node_ids = [str(binding["node_id"]) for binding in successor_bindings]
    return ",".join(node_ids) if node_ids else None
