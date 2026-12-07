"""Shared, policy-independent workflow trace schema (standard library only)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

SCHEMA = "topas-kvflow-fixed-workflow-trace/1"


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seal_trace(trace):
    trace.pop("trace_sha256", None)
    trace["trace_sha256"] = digest(trace)
    return trace


def validate_trace(trace, verify_hash=True):
    if trace.get("schema") != SCHEMA:
        raise ValueError("unsupported trace schema")
    if verify_hash:
        content = {k: v for k, v in trace.items() if k != "trace_sha256"}
        if digest(content) != trace.get("trace_sha256"):
            raise ValueError("trace hash mismatch")
    workflow = trace["workflow"]
    nodes = workflow["nodes"]
    if len(nodes) != len(set(nodes)) or not nodes:
        raise ValueError("duplicate or empty workflow nodes")
    node_set = set(nodes)
    prefix_map = workflow["prefix_by_node"]
    successors = workflow["successors"]
    for node in nodes:
        if prefix_map[node] not in trace["prefixes"]:
            raise ValueError("missing prefix binding")
        if set(successors.get(node, [])) - node_set:
            raise ValueError("unknown workflow successor")
    for key, prefix in trace["prefixes"].items():
        ids = prefix["input_ids"]
        if not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("invalid prefix token ids")
        if prefix["token_count"] != len(ids) or prefix["token_sha256"] != digest(ids):
            raise ValueError("prefix token hash/count mismatch")
    task_ids = set()
    previous_arrival = -1.0
    call_count = 0
    for task in trace["tasks"]:
        tid = task["task_id"]
        if tid in task_ids:
            raise ValueError("duplicate task id")
        task_ids.add(tid)
        arrival = task["arrival_offset_sec"]
        if not isinstance(arrival, (float, int)) or not math.isfinite(arrival) or arrival < previous_arrival:
            raise ValueError("invalid or decreasing arrival offset")
        previous_arrival = arrival
        calls = task["calls"]
        if not calls:
            raise ValueError("task has no calls")
        by_id = {c["call_id"]: c for c in calls}
        if len(by_id) != len(calls):
            raise ValueError("duplicate call id")
        seen = set()
        for call in calls:
            if call["node_id"] not in node_set or prefix_map[call["node_id"]] != call["prefix_id"]:
                raise ValueError("node/prefix binding mismatch")
            deps = call["depends_on"]
            if len(deps) != len(set(deps)) or not set(deps) <= seen:
                raise ValueError("dependencies must reference earlier calls (acyclic order)")
            seen.add(call["call_id"])
            ids = call["input_ids"]
            prefix_ids = trace["prefixes"][call["prefix_id"]]["input_ids"]
            if ids[:len(prefix_ids)] != prefix_ids:
                raise ValueError("prompt does not start with static prefix")
            if any(type(i) is not int or i < 0 for i in ids):
                raise ValueError("invalid prompt token ids")
            if call["prompt_tokens"] != len(ids) or call["prompt_token_sha256"] != digest(ids):
                raise ValueError("prompt token hash/count mismatch")
            if type(call["max_new_tokens"]) is not int or call["max_new_tokens"] <= 0:
                raise ValueError("invalid fixed output length")
            delay = call["tool_delay_sec"]
            if not isinstance(delay, (int, float)) or not math.isfinite(delay) or delay < 0:
                raise ValueError("invalid tool delay")
        represented = {call["node_id"] for call in calls}
        if represented != node_set:
            raise ValueError("task must cover every workflow node")
        # Enforce the declared workflow edges as well as request-level acyclicity.
        node_calls = {node: [c for c in calls if c["node_id"] == node] for node in nodes}
        for node in nodes:
            for left, right in zip(node_calls[node], node_calls[node][1:]):
                if left["call_id"] not in right["depends_on"]:
                    raise ValueError("same-stage turns must be ordered")
            for child in successors.get(node, []):
                if node_calls[node][-1]["call_id"] not in node_calls[child][0]["depends_on"]:
                    raise ValueError("missing workflow predecessor dependency")
        call_count += len(calls)
    manifest = trace["manifest"]
    if manifest["num_tasks"] != len(trace["tasks"]) or manifest["num_calls"] != call_count:
        raise ValueError("manifest task/call count mismatch")
    if manifest["arrival_sha256"] != digest([t["arrival_offset_sec"] for t in trace["tasks"]]):
        raise ValueError("arrival hash mismatch")
    if manifest["call_plan_sha256"] != digest([
        [t["task_id"], [[c["call_id"], c["node_id"], c["prefix_id"], c["depends_on"],
                        c["prompt_token_sha256"], c["max_new_tokens"], c["tool_delay_sec"]]
                       for c in t["calls"]]] for t in trace["tasks"]]):
        raise ValueError("call plan hash mismatch")
    return {"num_tasks": len(task_ids), "num_calls": call_count, "trace_sha256": trace["trace_sha256"]}


def finalize_manifest(trace):
    trace["manifest"]["num_tasks"] = len(trace["tasks"])
    trace["manifest"]["num_calls"] = sum(len(t["calls"]) for t in trace["tasks"])
    trace["manifest"]["arrival_sha256"] = digest([t["arrival_offset_sec"] for t in trace["tasks"]])
    trace["manifest"]["call_plan_sha256"] = digest([
        [t["task_id"], [[c["call_id"], c["node_id"], c["prefix_id"], c["depends_on"],
                        c["prompt_token_sha256"], c["max_new_tokens"], c["tool_delay_sec"]]
                       for c in t["calls"]]] for t in trace["tasks"]])
    seal_trace(trace)
    validate_trace(trace)
    return trace
