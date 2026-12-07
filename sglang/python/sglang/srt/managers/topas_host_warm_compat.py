"""Preparation-only TOPAS host-warm adapter. No scoring or search changes."""
import hashlib
import json
import math
import os

HARD_TOKEN_CAP = 36418
HASH_SCHEME = "sha256(UTF-8 JSON integer list, compact separators)"

def token_digest(ids):
    return hashlib.sha256(json.dumps(list(ids), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()

def _tensor_bytes(data):
    logical, allocated, storages = 0, 0, set()
    def visit(value):
        nonlocal logical, allocated
        if isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif hasattr(value, "numel") and hasattr(value, "element_size"):
            if str(value.device) != "cpu":
                raise RuntimeError("Host snapshot contains a non-CPU tensor")
            logical += int(value.numel()) * int(value.element_size())
            storage = value.untyped_storage()
            identity = (int(storage.data_ptr()), int(storage.nbytes()))
            if identity not in storages:
                allocated += identity[1]
                storages.add(identity)
        else:
            raise RuntimeError("Unsupported CPU snapshot leaf type: " + type(value).__name__)
    visit(data)
    return logical, allocated

def measured_kv_bytes_per_token(cache):
    pool = cache.token_to_kv_pool_allocator.get_kvcache()
    buffers = list(pool.k_buffer) + list(pool.v_buffer)
    if not buffers:
        raise RuntimeError("Cannot derive bytes/token from empty K/V buffers")
    return sum(math.prod(list(buf.shape)[1:]) * int(buf.element_size()) for buf in buffers)

def cpu_state(cache):
    entries, total_tokens, logical, allocated = [], 0, 0, 0
    for aid, entry in sorted(cache._cpu_swap_cache.items()):
        ids, prefix_tokens, entry_logical, entry_allocated = [], 0, 0, 0
        if len(entry.node_snapshots) != 1:
            raise RuntimeError("Expected one exact root-relative static-prefix snapshot per agent")
        for key, data, count in entry.node_snapshots:
            key_ids = list(key.token_ids)
            if len(key_ids) != int(count):
                raise RuntimeError("Snapshot key length differs from declared token count")
            ids.extend(key_ids)
            prefix_tokens += int(count)
            a, b = _tensor_bytes(data)
            entry_logical += a
            entry_allocated += b
        entries.append({"extra_key": str(aid), "prefix_id": getattr(cache, "_topas_host_prefix_ids", {}).get(str(aid), str(aid)),
                        "tokens": prefix_tokens, "token_count": prefix_tokens,
                        "token_sha256": token_digest(ids),
                        "tensor_logical_bytes": entry_logical,
                        "tensor_storage_allocated_bytes": entry_allocated})
        total_tokens += prefix_tokens
        logical += entry_logical
        allocated += entry_allocated
    return {"allocation_kind": "exact per-agent static-prefix CPU tensor snapshots; not a full preallocated host allocator",
            "agents": entries, "tokens": total_tokens, "tensor_logical_bytes": logical,
            "tensor_storage_allocated_bytes": allocated, "hash_scheme": HASH_SCHEME}

def enforce_swap_budget(cache, agent_id, prefix_len):
    cap = getattr(cache, "_topas_host_token_cap", None)
    if cap is None:
        return
    expected = cache._topas_host_expected_prefixes
    if str(agent_id) not in expected or int(prefix_len) != len(expected[str(agent_id)]):
        raise RuntimeError("Host-cap adapter forbids unknown/changed prefix: " + str(agent_id))
    state = cpu_state(cache)
    replaced = next((r for r in state["agents"] if r["extra_key"] == str(agent_id)), None)
    prior_tokens = replaced["tokens"] if replaced else 0
    prior_bytes = replaced["tensor_storage_allocated_bytes"] if replaced else 0
    # Include the old snapshot while constructing the new one: hard cap includes transient coexistence.
    prospective_tokens = state["tokens"] + int(prefix_len)
    prospective_bytes = state["tensor_storage_allocated_bytes"] + int(prefix_len) * cache._topas_host_kv_bytes_per_token
    if prospective_tokens > cap or prospective_bytes > cache._topas_host_byte_cap:
        raise RuntimeError("CPU prefix snapshot hard cap would be exceeded")
    # Retained for explicit audit of replacement rather than silently double-counting stored state.
    cache._topas_host_last_budget_check = {"agent": str(agent_id), "stored_tokens": state["tokens"],
        "new_tokens": int(prefix_len), "replaced_tokens": prior_tokens, "replaced_bytes": prior_bytes}

def validate_pending_snapshot(cache, agent_id, entry):
    if getattr(cache, "_topas_host_token_cap", None) is None:
        return
    expected_ids = cache._topas_host_expected_prefixes[str(agent_id)]
    if len(entry.node_snapshots) != 1 or list(entry.node_snapshots[0][0].token_ids) != expected_ids:
        raise RuntimeError("New CPU snapshot does not contain the authoritative static prefix")
    logical, allocated = _tensor_bytes(entry.node_snapshots[0][1])
    predicted = len(expected_ids) * cache._topas_host_kv_bytes_per_token
    if logical != predicted or allocated > predicted:
        raise RuntimeError("CPU snapshot byte count differs from measured bytes/token")

def _tree_state(cache):
    stack = list(cache.root_node.children.values())
    nodes, tokens, locked = 0, 0, 0
    while stack:
        node = stack.pop()
        nodes += 1
        tokens += len(node.key)
        locked += int(getattr(node, "lock_ref", 0) != 0)
        stack.extend(node.children.values())
    return {"nodes": nodes, "tokens": tokens, "locked_nodes": locked}

def _idle(scheduler):
    if scheduler.waiting_queue or not scheduler.running_batch.is_empty():
        raise RuntimeError("Preparation requires no waiting or running requests")
    if getattr(scheduler, "chunked_req", None) is not None:
        raise RuntimeError("Preparation requires no chunked request")
    for batch in [getattr(scheduler, "cur_batch", None), getattr(scheduler, "last_batch", None)] + list(getattr(scheduler, "running_mbs", []) or []):
        if batch is not None and any(not r.finished() for r in getattr(batch, "reqs", [])):
            raise RuntimeError("Preparation found an unfinished request in a batch")
    req_pool = scheduler.req_to_token_pool
    if req_pool.available_size() != req_pool.size:
        raise RuntimeError("Preparation requires every request slot to be free")
    if _tree_state(scheduler.tree_cache)["locked_nodes"]:
        raise RuntimeError("Preparation requires every non-root radix lock to be released")

def snapshot(scheduler):
    cache = scheduler.tree_cache
    cpu = cpu_state(cache)
    allocator = scheduler.token_to_kv_pool_allocator
    capacity = int(allocator.size) // int(allocator.page_size) * int(allocator.page_size)
    gpu = {"allocator_capacity_tokens": capacity, "allocator_free_tokens": int(allocator.available_size()),
           "active_agents": sorted(cache._active_agents), "resident_prefixes": [
               aid for aid in sorted(cache._agent_sys_prompt_len) if cache.is_agent_resident(aid)],
           "radix": _tree_state(cache), "page_size": int(scheduler.page_size)}
    gpu["allocated_tokens"] = capacity - gpu["allocator_free_tokens"]
    cap = getattr(cache, "_topas_host_token_cap", None)
    byte_cap = getattr(cache, "_topas_host_byte_cap", None)
    expected = getattr(cache, "_topas_host_expected_prefixes", {})
    rows = {r["extra_key"]: r for r in cpu["agents"]}
    integrity = bool(expected and set(rows) == set(expected) and all(
        rows[aid]["tokens"] == len(ids) and rows[aid]["token_sha256"] == token_digest(ids)
        for aid, ids in expected.items()))
    return {"variant": "TOPAS-delta-current-snapshot+hostwarm-compat",
            "configured": cap is not None, "host_token_cap": cap, "host_byte_cap": byte_cap,
            "kv_bytes_per_token": getattr(cache, "_topas_host_kv_bytes_per_token", None),
            "cpu": cpu, "gpu": gpu,
            "effective_gpu_capacity_tokens": capacity, "page_size": int(scheduler.page_size),
            "cpu_budget_tokens": cap, "actual_host_tokens": cpu["tokens"],
            "actual_host_allocated_bytes": cpu["tensor_storage_allocated_bytes"],
            "gpu_allocated_tokens": gpu["allocated_tokens"], "pending_transfers": 0,
            "prefixes": cpu["agents"],
            "waiting_requests": len(scheduler.waiting_queue),
            "running_requests": len(scheduler.running_batch.reqs),
            "req_pool_free": scheduler.req_to_token_pool.available_size(),
            "req_pool_capacity": scheduler.req_to_token_pool.size,
            "hostwarm_gpuempty_verified": bool(cap is not None and
                integrity and
                not gpu["active_agents"] and not gpu["resident_prefixes"] and
                gpu["allocated_tokens"] == 0 and gpu["radix"]["tokens"] == 0 and
                cpu["tokens"] <= cap and cpu["tensor_storage_allocated_bytes"] <= byte_cap),
            "prometheus_counter_policy": "Monotonic counters are not rewritten; use pre/post preparation-boundary deltas. Cache, TOPAS solver/credit statistics and scheduler workload counters are reset."}

def _reset_gpu_keep_cpu(scheduler, saved_cpu, reset_online):
    cache = scheduler.tree_cache
    scheduler.cur_batch = None
    scheduler.last_batch = None
    # This is an explicit preparation operation, not Scheduler.flush_cache.
    # Retained CPU objects survive reset through saved_cpu references.
    cache.reset()
    cache._cpu_swap_cache.update(saved_cpu)
    scheduler.req_to_token_pool.clear()
    scheduler.token_to_kv_pool_allocator.clear()
    if getattr(scheduler, "grammar_backend", None):
        scheduler.grammar_backend.reset()
    reset_online(cache)
    cache.reset_evict_stats()
    for attr in ("num_generated_tokens", "forward_ct_decode", "spec_num_total_accepted_tokens",
                 "spec_num_total_forward_ct", "cum_spec_accept_length", "cum_spec_accept_count",
                 "_ours_last_reschedule_time", "_ours_last_waiting_count",
                 "_ours_last_running_count", "_ours_last_budget"):
        if hasattr(scheduler, attr):
            setattr(scheduler, attr, 0)
    for attr in ("_ours_last_waiting_sig", "_ours_last_running_sig"):
        if hasattr(scheduler, attr):
            setattr(scheduler, attr, ())
    scheduler._ours_oom_retry_state = None

def control(scheduler, payload, reset_online=None):
    if not isinstance(payload, dict):
        raise RuntimeError("control payload must be an object")
    if scheduler.schedule_policy != "topas" or not hasattr(scheduler.tree_cache, "_cpu_swap_cache"):
        raise RuntimeError("Host control requires the TOPAS OursRadixCache backend")
    action = payload.get("command", payload.get("action", "snapshot"))
    action = {"snapshot": "status", "finalize_host_warm": "finalize"}.get(action, action)
    if action == "status":
        return snapshot(scheduler)
    if action not in {"configure", "finalize", "reset_scheduler_only"}:
        raise RuntimeError("Unknown host-control action")
    _idle(scheduler)
    if reset_online is None:
        from sglang.srt.managers.ours_scheduler import reset_topas_state
        reset_online = reset_topas_state
    cache = scheduler.tree_cache
    if action == "reset_scheduler_only":
        before = snapshot(scheduler)
        if not before["hostwarm_gpuempty_verified"]:
            raise RuntimeError("Scheduler-only reset requires verified host-warm/GPU-empty state")
        reset_online(cache)
        cache.reset_evict_stats()
        scheduler.cur_batch = scheduler.last_batch = None
        for name in ("num_generated_tokens", "forward_ct_decode",
                     "_ours_last_reschedule_time", "_ours_last_waiting_count",
                     "_ours_last_running_count", "_ours_last_budget"):
            if hasattr(scheduler, name):
                setattr(scheduler, name, 0)
        for name in ("_ours_last_waiting_sig", "_ours_last_running_sig"):
            if hasattr(scheduler, name):
                setattr(scheduler, name, ())
        scheduler._ours_oom_retry_state = None
        after = snapshot(scheduler)
        if after["cpu"] != before["cpu"] or after["gpu"] != before["gpu"]:
            raise RuntimeError("Scheduler-only reset changed cache residency")
        after["action"] = action
        after["warmup_statistics_excluded"] = True
        return after
    if action == "configure":
        items = payload.get("items")
        if not isinstance(items, list) or not items:
            raise RuntimeError("configure requires authoritative prefix items")
        expected = {}
        prefix_ids = {}
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("extra_key"), str) or not item["extra_key"]:
                raise RuntimeError("Each prefix requires a nonempty extra_key")
            ids = item.get("input_ids")
            if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
                raise RuntimeError("Each prefix requires nonnegative integer input_ids")
            if item.get("token_count", len(ids)) != len(ids):
                raise RuntimeError("Authoritative prefix token_count mismatch")
            aid = item["extra_key"]
            prefix_ids[aid] = item.get("prefix_id", aid)
            if aid in expected:
                raise RuntimeError("Duplicate prefix extra_key")
            if item.get("token_sha256") not in {None, token_digest(ids)}:
                raise RuntimeError("Authoritative prefix token hash mismatch")
            expected[aid] = list(ids)
        cap = payload.get("cpu_budget_tokens", payload.get("host_token_cap", HARD_TOKEN_CAP))
        if type(cap) is not int or not 0 < cap <= HARD_TOKEN_CAP:
            raise RuntimeError("host_token_cap must be a positive integer <= 36418")
        total = sum(map(len, expected.values()))
        if total > cap:
            raise RuntimeError("Required prefix total exceeds host hard cap")
        measured_mu = measured_kv_bytes_per_token(cache)
        if payload.get("kv_bytes_per_token", measured_mu) != measured_mu:
            raise RuntimeError("Configured bytes/token differs from actual model KV layout")
        _reset_gpu_keep_cpu(scheduler, {}, reset_online)
        cache._agent_sys_prompt_len = {aid: len(ids) for aid, ids in expected.items()}
        cache._topas_host_expected_prefixes = expected
        cache._topas_host_prefix_ids = prefix_ids
        cache._topas_host_token_cap = cap
        cache._topas_host_kv_bytes_per_token = measured_mu
        cache._topas_host_byte_cap = cap * measured_mu
        state = snapshot(scheduler)
        state["configured_prefix_tokens"] = total
        state["action"] = action
        return state
    if not hasattr(cache, "_topas_host_expected_prefixes"):
        raise RuntimeError("configure must precede finalize")
    expected = cache._topas_host_expected_prefixes
    cache.set_active_agents(set())
    if cache._active_agents:
        raise RuntimeError("Prefix deactivation did not finish")
    before = cpu_state(cache)
    rows = {r["extra_key"]: r for r in before["agents"]}
    if set(rows) != set(expected):
        raise RuntimeError("CPU snapshot agent set differs from required prefixes: " +
                           json.dumps({"required": sorted(expected), "available": sorted(rows)}))
    for aid, ids in expected.items():
        row = rows[aid]
        if row["tokens"] != len(ids) or row["token_sha256"] != token_digest(ids):
            raise RuntimeError("CPU prefix key/hash mismatch: " + aid)
        if row["tensor_logical_bytes"] != len(ids) * cache._topas_host_kv_bytes_per_token:
            raise RuntimeError("CPU prefix tensor byte count mismatch: " + aid)
    if before["tokens"] > cache._topas_host_token_cap or before["tensor_storage_allocated_bytes"] > cache._topas_host_byte_cap:
        raise RuntimeError("CPU snapshots exceed hard cap")
    saved_cpu = dict(cache._cpu_swap_cache)
    _reset_gpu_keep_cpu(scheduler, saved_cpu, reset_online)
    after = snapshot(scheduler)
    if after["cpu"] != before or not after["hostwarm_gpuempty_verified"]:
        raise RuntimeError("Post-reset host-warm/GPU-empty invariant failed")
    after["action"] = action
    after["cache_and_online_statistics_reset"] = True
    return after
