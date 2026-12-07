"""Frozen nine-stage, shared-prefix TL metadata with original multi-call stages.

Only a pre-generated prior profile is read. No runtime completion records,
future outputs, or future arrivals are inspected. The profile producer must
freeze the original StageTimeStats._prior_request_time formula:
_f_prefill(max(full_input_tokens, 1), batch_size=1)
+ min(max_new_tokens, configured_clip) * configured_decode_seconds_per_token.

Required environment:
  TOPAS_WORKFLOW_PROFILE_PATH: absolute path to a UTF-8 JSON profile
  TOPAS_WORKFLOW_PROFILE_SHA256: SHA256 of that exact file's bytes

JSON contract:
  schema = "topas-workflow-prior-profile/1"
  trace_sha256 = the sealed trace's semantic trace_sha256, not file SHA256
  workflow_id = workflow_fingerprint(trace["workflow"])
  single_request_per_stage = false
  stage_profiles[node_id] = {
    profile_total_service: positive finite seconds,
    profile_request_service: positive finite seconds,
    request_shapes: [{prompt_tokens: int, max_new_tokens: int}, ...]
  }

Total prior is the global mean per-task stage sum; request prior is the global
per-call mean. Every accepted current request shape is enumerated offline.
Only the current call carries its explicit stage-last event; no future per-task
call count or realized service is sent. The native finite-tail estimator is unchanged.
Profile provenance may be stored as additional top-level JSON fields.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from collections import deque
from pathlib import Path

PROFILE_SCHEMA = "topas-workflow-prior-profile/1"
PROFILE_PATH_ENV = "TOPAS_WORKFLOW_PROFILE_PATH"
PROFILE_SHA_ENV = "TOPAS_WORKFLOW_PROFILE_SHA256"
_CONTEXT_ATTRIBUTE = "_topas_frozen_workflow_profile"


def _nonempty_string(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a nonempty string without surrounding whitespace")
    return value


def _positive_number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive finite seconds")
    return float(value)


def _canonical_workflow(workflow):
    if not isinstance(workflow, dict):
        raise ValueError("workflow must be an object")
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("workflow.nodes must be a nonempty list")
    for node in nodes:
        _nonempty_string(node, "node_id")
    if len(set(nodes)) != len(nodes):
        raise ValueError("duplicate workflow node")
    node_set = set(nodes)
    mappings = {}
    for name in ("successors", "prefix_by_node", "depth"):
        mapping = workflow.get(name)
        if not isinstance(mapping, dict) or set(mapping) != node_set:
            raise ValueError(f"workflow.{name} must cover exactly all nodes")
        mappings[name] = mapping
    successors = {}
    indegree = dict.fromkeys(nodes, 0)
    for node in nodes:
        values = mappings["successors"][node]
        if not isinstance(values, list) or any(v not in node_set for v in values):
            raise ValueError(f"invalid successor list for {node}")
        if len(set(values)) != len(values) or node in values:
            raise ValueError(f"duplicate or self successor for {node}")
        successors[node] = sorted(values)
        for child in values:
            indegree[child] += 1
        _nonempty_string(mappings["prefix_by_node"][node], f"agent_id for {node}")
        depth = mappings["depth"][node]
        if type(depth) is not int or depth < 0:
            raise ValueError(f"invalid stage_id for {node}")
    queue = deque(sorted(n for n in nodes if indegree[n] == 0))
    expected_depth = dict.fromkeys(nodes, 0)
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for child in successors[node]:
            expected_depth[child] = max(expected_depth[child], expected_depth[node] + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if visited != len(nodes):
        raise ValueError("workflow contains a cycle")
    if mappings["depth"] != expected_depth:
        raise ValueError("stage_id/depth differs from DAG longest-path depth")
    return [
        {
            "node_id": node,
            "agent_id": mappings["prefix_by_node"][node],
            "stage_id": mappings["depth"][node],
            "successors": successors[node],
        }
        for node in sorted(nodes)
    ]


def workflow_fingerprint(workflow):
    """Return a deterministic topology, stage, and prefix-binding identity."""
    encoded = json.dumps(
        _canonical_workflow(workflow),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_workflow_metadata(workflow, stage_profiles):
    """Pure builder; service seconds must come from frozen offline priors."""
    nodes = _canonical_workflow(workflow)
    if not isinstance(stage_profiles, dict) or set(stage_profiles) != {
        node["node_id"] for node in nodes
    }:
        raise ValueError("stage_profiles must cover exactly all workflow nodes")
    output = []
    for node in nodes:
        profile = stage_profiles[node["node_id"]]
        if not isinstance(profile, dict):
            raise ValueError(f"profile for {node['node_id']} must be an object")
        total = _positive_number(
            profile.get("profile_total_service"), "profile_total_service"
        )
        request = _positive_number(
            profile.get("profile_request_service"), "profile_request_service"
        )
        if total < request:
            raise ValueError("profile_total_service cannot be below request service")
        output.append({
            **node,
            "profile_total_service": total,
            "profile_request_service": request,
        })
    return {"workflow_id": workflow_fingerprint(workflow), "nodes": output}


def _validated_shapes(profile, node_id):
    shapes = profile.get("request_shapes")
    if not isinstance(shapes, list) or not shapes:
        raise ValueError(f"request_shapes must be nonempty for {node_id}")
    accepted = set()
    for shape in shapes:
        if not isinstance(shape, dict) or set(shape) != {"prompt_tokens", "max_new_tokens"}:
            raise ValueError(f"invalid request shape for {node_id}")
        values = (shape["prompt_tokens"], shape["max_new_tokens"])
        if any(type(value) is not int or value <= 0 for value in values):
            raise ValueError(f"request shape must contain positive integers for {node_id}")
        if values in accepted:
            raise ValueError(f"duplicate request shape for {node_id}")
        accepted.add(values)
    return frozenset(accepted)


def _load_profile(ctx):
    path_text = os.environ.get(PROFILE_PATH_ENV)
    expected_sha = os.environ.get(PROFILE_SHA_ENV)
    if not path_text or not expected_sha:
        raise ValueError("frozen workflow profile path and SHA256 are required")
    path = Path(path_text)
    if not path.is_absolute():
        raise ValueError("workflow profile path must be absolute")
    if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
        raise ValueError("workflow profile SHA256 must be 64 lowercase hex characters")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("workflow profile file SHA256 mismatch")
    profile = json.loads(raw.decode("utf-8"))
    if not isinstance(profile, dict) or profile.get("schema") != PROFILE_SCHEMA:
        raise ValueError("unsupported workflow prior profile schema")
    trace = ctx.trace
    if profile.get("trace_sha256") != trace.get("trace_sha256"):
        raise ValueError("workflow profile is bound to a different sealed trace")
    if profile.get("single_request_per_stage") is not False:
        raise ValueError("TL requires an explicit multi-request-stage profile")
    metadata = build_workflow_metadata(trace["workflow"], profile.get("stage_profiles"))
    if profile.get("workflow_id") != metadata["workflow_id"]:
        raise ValueError("workflow profile topology/prefix/stage identity mismatch")
    shapes = {}
    for node in metadata["nodes"]:
        node_id = node["node_id"]
        shapes[node_id] = _validated_shapes(profile["stage_profiles"][node_id], node_id)
    return {
        "metadata": metadata,
        "nodes": {node["node_id"]: node for node in metadata["nodes"]},
        "shapes": shapes,
        "profile_path": str(path),
        "profile_sha256": expected_sha,
    }


def prepare(ctx):
    """Load and verify the pre-generated profile before timed replay."""
    if hasattr(ctx, _CONTEXT_ATTRIBUTE):
        delattr(ctx, _CONTEXT_ATTRIBUTE)
    setattr(ctx, _CONTEXT_ATTRIBUTE, _load_profile(ctx))


def before_call(ctx, task, call, payload):
    """Attach complete fixed topology and priors without changing call contents."""
    bundle = getattr(ctx, _CONTEXT_ATTRIBUTE, None)
    if bundle is None:
        raise ValueError("workflow metadata prepare hook was not completed")
    node = bundle["nodes"].get(call.get("node_id"))
    if node is None:
        raise ValueError("current call node is not in the complete frozen workflow")
    if call.get("prefix_id") != node["agent_id"] or payload.get("extra_key") != node["agent_id"]:
        raise ValueError("current call prefix differs from frozen workflow binding")
    if type(call.get("turn_idx")) is not int or call["turn_idx"] < 0:
        raise ValueError("TL turn_idx must be an explicit nonnegative integer")
    stage_last=call.get("topas_stage_last")
    if type(stage_last) is not bool:
        raise ValueError("TL current call requires explicit boolean topas_stage_last")
    ids = payload.get("input_ids")
    params = payload.get("sampling_params")
    if not isinstance(ids, list) or not isinstance(params, dict):
        raise ValueError("current call requires input_ids and sampling_params")
    shape = (len(ids), params.get("max_new_tokens"))
    if (type(call.get("prompt_tokens")) is not int
            or type(call.get("max_new_tokens")) is not int
            or type(shape[1]) is not int
            or shape != (call["prompt_tokens"], call["max_new_tokens"])):
        raise ValueError("actual request shape differs from current frozen call")
    if shape not in bundle["shapes"][node["node_id"]]:
        raise ValueError("current request shape is absent from the frozen stage profile")
    custom = params.get("custom_params")
    if not isinstance(custom, dict):
        raise ValueError("current request is missing replay custom_params")
    if (custom.get("task_id") != task.get("task_id")
            or custom.get("workflow_node_id") != node["node_id"]
            or type(custom.get("dag_step")) is not int
            or custom["dag_step"] != node["stage_id"]
            or type(custom.get("total_stages")) is not int
            or custom["total_stages"] != len(bundle["nodes"])):
        raise ValueError("current task/node/stage metadata differs from frozen workflow")
    expected_successors = [
        {"node_id": successor, "extra_key": bundle["nodes"][successor]["agent_id"]}
        for successor in node["successors"]
    ]
    actual_successors = custom.get("workflow_successors")
    if (not isinstance(actual_successors, list)
            or sorted(actual_successors, key=lambda entry: entry.get("node_id", ""))
            != expected_successors):
        raise ValueError("current successor bindings differ from the frozen workflow")
    if custom.get("topas_cache_warmup") is True:
        raise ValueError("a fixed measured replay call cannot be marked as cache warmup")
    return {
        **payload,
        "sampling_params": {
            **params,
            "custom_params": {
                **custom,
                "topas_workflow": copy.deepcopy(bundle["metadata"]),
                "topas_stage_last": stage_last,
            },
        },
    }
