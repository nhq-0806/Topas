#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-agent chain experiment runner.

Based on the proven chain3 benchmark skeleton, but reads agent definitions
(system prompts, extra_key, max_new_tokens) and user queries from external
files instead of generating synthetic filler text.

Workflow topology and prompts come from metagpt_workflow.py + metagpt_prompts/*.txt.
User queries come from metagpt_softwaredev.json.

Usage::

    # 1) Start SGLang server
    ./start_sglang.sh baseline1

    # 2) Run experiment
    python research_testbed/run_experiment.py --qps-list 0.1,0.125
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    import aiohttp
except ImportError as e:
    raise SystemExit("pip install aiohttp") from e

from research_testbed.topas_workflow import (
    legacy_next_agent,
    linear_successors,
    validate_workflow,
    workflow_successors,
)

_WARMUP_TAIL = "\n\n[warmup_ping]"
_DEFAULT_REQUEST_TIMEOUT_SEC = 3600.0

# ---------------------------------------------------------------------------
# Workflow definition loading
# ---------------------------------------------------------------------------

_PROMPTS_DIR = Path(__file__).resolve().parent / "metagpt_prompts"
_DEFAULT_DATASET = Path(__file__).resolve().parent / "metagpt_softwaredev.json"

# DAG node → (extra_key, prompt_filename, max_new_tokens, max_react_turns)
# max_react_turns: per-agent upper bound on ReAct tool-calling rounds.
#   1 = single-shot (no ReAct loop), >1 = multi-turn with tool call parsing.
# Chain order defines the TeamLeader-routed execution sequence:
#   Mike_1 → Alice → Mike_2 → Bob → Mike_3 → Eve → Mike_4 → Alex → Mike_5
_NODE_SPEC: Dict[str, Tuple[str, str, int, int]] = {
    "Mike_1": ("TeamLeader",      "TeamLeader.txt",      2048, 2),
    "Alice":  ("ProductManager",  "ProductManager.txt",  2048, 3),
    "Mike_2": ("TeamLeader",      "TeamLeader.txt",      2048, 1),
    "Bob":    ("Architect",       "Architect.txt",       2048, 3),
    "Mike_3": ("TeamLeader",      "TeamLeader.txt",      2048, 1),
    "Eve":    ("ProjectManager",  "ProjectManager.txt",  2048, 3),
    "Mike_4": ("TeamLeader",      "TeamLeader.txt",      2048, 1),
    "Alex":   ("Engineer",        "Engineer.txt",        2048, 3),
    "Mike_5": ("TeamLeader",      "TeamLeader.txt",      2048, 1),
}

_prompt_cache: Dict[str, str] = {}


def _read_prompt(filename: str) -> str:
    if filename not in _prompt_cache:
        path = _PROMPTS_DIR / filename
        _prompt_cache[filename] = path.read_text(encoding="utf-8").rstrip("\n")
    return _prompt_cache[filename]


def _load_workflow() -> Tuple[
    List[str], Dict[str, str], Dict[str, str],
    Dict[str, int], Dict[str, int], Dict[str, int],
]:
    """Return (agent_chain, extra_keys, unique_prompts, max_new_tokens, max_react_turns, dag_steps)."""
    agent_chain: List[str] = list(_NODE_SPEC.keys())
    extra_keys: Dict[str, str] = {}
    max_new_tokens: Dict[str, int] = {}
    max_react_turns: Dict[str, int] = {}
    dag_steps: Dict[str, int] = {}

    unique_prompts: Dict[str, str] = {}

    for step, (node_id, (ek, prompt_file, mnt, mrt)) in enumerate(_NODE_SPEC.items()):
        extra_keys[node_id] = ek
        max_new_tokens[node_id] = mnt
        max_react_turns[node_id] = mrt
        dag_steps[node_id] = step
        prompt_text = _read_prompt(prompt_file)
        if ek not in unique_prompts:
            unique_prompts[ek] = prompt_text

    return agent_chain, extra_keys, unique_prompts, max_new_tokens, max_react_turns, dag_steps


def _load_dataset(path: Path) -> List[Tuple[str, str]]:
    """Load (task_id, user_query) pairs from JSON dataset."""
    data = json.loads(path.read_text(encoding="utf-8"))
    rows: List[Tuple[str, str]] = []
    if isinstance(data, dict):
        tasks = data.get("tasks")
        if isinstance(tasks, list):
            for i, item in enumerate(tasks):
                tid = str(item.get("task_id", f"task_{i:05d}")).strip()
                uq = str(item.get("user_query", "")).strip()
                if uq:
                    rows.append((tid, uq))
        else:
            for tid, uq in data.items():
                if tid == "meta":
                    continue
                rows.append((str(tid).strip(), str(uq).strip()))
    elif isinstance(data, list):
        for i, item in enumerate(data):
            tid = str(item.get("task_id", f"task_{i:05d}")).strip()
            uq = str(item.get("user_query", "")).strip()
            if uq:
                rows.append((tid, uq))
    if not rows:
        raise ValueError(f"Dataset is empty: {path}")
    return rows


# ---------------------------------------------------------------------------
# Dataclasses (identical to chain3)
# ---------------------------------------------------------------------------

@dataclass
class RequestRunResult:
    task_id: str
    agent_id: str
    extra_key: str
    turn_idx: int              # ReAct turn index (0-based); always 0 when react_mode="none"
    task_arrival_offset_sec: float
    admitted_offset_sec: float
    finish_offset_sec: float
    work_time_sec: float
    wall_time_sec: float
    queue_time_sec: float
    prefill_latency_ms: float
    prompt_tokens: int
    cached_tokens: int
    actual_prefill_tokens: int
    completion_tokens: int
    sys_prompt_len_tokens: int
    sys_prompt_hit_tokens: int
    sys_prompt_full_hit_request: bool
    sys_prompt_partial_hit_request: bool
    sys_prompt_miss_request: bool


@dataclass
class TaskRunResult:
    task_id: str
    arrival_offset_sec: float
    finish_offset_sec: float
    jct_seconds: float
    total_prompt_tokens: int
    total_cached_tokens: int
    total_actual_prefill_tokens: int
    total_decode_tokens: int
    total_queue_time_sec: float
    request_count: int
    requests: List[RequestRunResult]


# ---------------------------------------------------------------------------
# Helpers (identical to chain3)
# ---------------------------------------------------------------------------

def _make_timeout(sec: Optional[float]) -> aiohttp.ClientTimeout:
    if sec is None or sec <= 0:
        # No timeout: requests may wait arbitrarily long in the queue
        return aiohttp.ClientTimeout(total=None, sock_connect=30.0, sock_read=None)
    return aiohttp.ClientTimeout(total=float(sec))


def _parse_float_list(text: str) -> List[float]:
    vals = [float(p.strip()) for p in text.split(",") if p.strip()]
    if not vals:
        raise ValueError("Expected a non-empty float list.")
    return vals


def _percentile(vals: Sequence[float], p: float) -> float:
    if not vals:
        return float("nan")
    sorted_vals = sorted(float(v) for v in vals)
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    w = idx - lo
    return sorted_vals[lo] * (1.0 - w) + sorted_vals[hi] * w


def _stats(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {}
    vals_f = [float(v) for v in vals]
    return {
        "n": float(len(vals_f)),
        "mean": statistics.mean(vals_f),
        "median": statistics.median(vals_f),
        "stdev": statistics.stdev(vals_f) if len(vals_f) > 1 else 0.0,
        "min": min(vals_f),
        "max": max(vals_f),
        "p95": _percentile(vals_f, 95.0),
        "p99": _percentile(vals_f, 99.0),
    }


# ---------------------------------------------------------------------------
# ReAct tool-call parsing & mock execution
# ---------------------------------------------------------------------------

_TOOL_CALL_RE = re.compile(
    r"```json\s*(\[.*?\])\s*```", re.DOTALL
)
_TOOL_CALL_BARE_RE = re.compile(
    r"(\[\s*\{.*?\}\s*\])", re.DOTALL
)

_MOCK_OBSERVATION_FILLER = (
    "Tool execution completed successfully. Status=OK. "
    "The intermediate result has been validated against the constraint set. "
    "Confidence=0.95, latency_ms=12, memory_within_bounds=true. "
    "Proceed to the next reasoning step with the updated context. "
)


def _parse_tool_calls(text: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Extract tool-call JSON commands from model output.

    Returns (tool_calls, is_finished).
    is_finished=True means the agent signalled completion (``end`` command,
    ``reply_to_human``, or no tool calls found).
    """
    match = _TOOL_CALL_RE.search(text)
    if not match:
        match = _TOOL_CALL_BARE_RE.search(text)
    if not match:
        return [], True

    try:
        commands = json.loads(match.group(1))
    except (json.JSONDecodeError, TypeError):
        return [], True

    if not isinstance(commands, list):
        return [], True

    calls: List[Dict[str, Any]] = []
    finished = False
    for cmd in commands:
        if not isinstance(cmd, dict):
            continue
        name = str(cmd.get("command_name", ""))
        if name == "end":
            finished = True
        elif "reply_to_human" in name:
            finished = True
            calls.append(cmd)
        else:
            calls.append(cmd)

    if not calls:
        finished = True
    return calls, finished


def _mock_observation(command_name: str, target_tokens: int = 50) -> str:
    """Build a fixed-length mock observation for a tool call."""
    prefix = f"[Observation from {command_name}]: "
    target_chars = max(20, target_tokens * 4)
    body = (_MOCK_OBSERVATION_FILLER * (target_chars // len(_MOCK_OBSERVATION_FILLER) + 1))
    return (prefix + body)[:target_chars]


# ---------------------------------------------------------------------------
# Tool-delay profile (for simulating realistic tool execution gaps)
# ---------------------------------------------------------------------------
_MAX_TOOL_DELAY_CAP = 30.0  # hard cap on any single sampled delay (seconds)

# Tools whose latency is dominated by an internal LLM call, or pure control
# routing: these incur no *tool* sleep in the simulation.
_NO_DELAY_TOOLS = {
    "WritePRD.run",
    "WriteDesign.run",
    "WriteTasks.run",
    "CodeReview.review",
    "CodeReview.fix",
    "SearchEnhancedQA.run",
    "DataAnalyst.write_and_exec_code",
    "Engineer2.write_new_code",
}

_PLANNING_TOOLS = {
    "Plan.append_task",
    "Plan.finish_current_task",
    "Plan.reset_task",
    "Plan.replace_task",
    "end",
}

_SHELL_TOOLS = {"Terminal.run_command"}


def _categorize_tool(command_name: str) -> str:
    """Map a command_name to a tool-delay category.

    Mirrors analyze_tool_latency._categorize. Categories that represent LLM
    calls or pure control routing return 'none' (no tool sleep).
    """
    name = str(command_name or "")
    if name in _NO_DELAY_TOOLS:
        return "none"
    if name.startswith("RoleZero.") or name.startswith("TeamLeader."):
        return "none"
    if name in _PLANNING_TOOLS:
        return "planning"
    if name in _SHELL_TOOLS:
        return "shell"
    if name.startswith("Browser."):
        return "web"
    if name.startswith("Editor."):
        return "file_io"
    return "other"


def _stable_seed(*parts: Any) -> int:
    """Process-independent 32-bit seed from arbitrary parts.

    Built-in hash() randomises strings per process (PYTHONHASHSEED), which would
    make frozen delays differ between the ours and baseline runs (separate
    processes). hashlib is stable across processes, guaranteeing every scheduler
    replays identical tool delays.
    """
    key = "|".join(str(p) for p in parts)
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _load_tool_delay_profile(
    path: Optional[str],
) -> Optional[Dict[str, Tuple[float, float]]]:
    """Load per-category lognormal (mu, sigma) params from tool_delay_profile.json.

    Returns a dict {category: (mu, sigma)} for every lognormal category found
    (file_io, shell, web, planning, other, aggregate_no_llm, ...). Returns
    ``None`` when no profile is configured or usable. The per-category params
    let us inject realistic, tool-specific delays instead of one aggregate.
    """
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"[warn] tool-delay-profile {p} not found, skipping delays")
        return None
    with open(p, encoding="utf-8") as f:
        profile = json.load(f)

    params: Dict[str, Tuple[float, float]] = {}
    for cat, entry in profile.items():
        if isinstance(entry, dict) and entry.get("distribution") == "lognormal":
            params[cat] = (float(entry["mu"]), float(entry["sigma"]))

    if not params:
        print("[warn] no usable lognormal distribution in profile, skipping delays")
        return None

    cats = ", ".join(f"{k}(mu={v[0]:.2f},sigma={v[1]:.2f})" for k, v in sorted(params.items()))
    print(f"[tool-delay] loaded per-category profile: {cats}")
    return params


def _frozen_tool_delay(
    profile: Dict[str, Tuple[float, float]],
    *,
    task_id: str,
    turn_idx: int,
    command_name: str,
    occurrence: int,
) -> float:
    """Deterministic per-tool delay, frozen by (task_id, turn_idx, command, occ).

    The same (task, turn, command, occurrence) always yields the same delay
    across processes, so every scheduling policy replays an identical tool-delay
    stream. Returns 0.0 for LLM/control tools or unknown categories.
    """
    cat = _categorize_tool(command_name)
    if cat == "none":
        return 0.0
    params = profile.get(cat) or profile.get("aggregate_no_llm")
    if params is None:
        return 0.0
    mu, sigma = params
    seed = _stable_seed(task_id, turn_idx, command_name, occurrence)
    rng = random.Random(seed)
    delay = rng.lognormvariate(mu, sigma)
    return min(delay, _MAX_TOOL_DELAY_CAP)


# ---------------------------------------------------------------------------
# Prompt / sampling helpers
# ---------------------------------------------------------------------------

def _build_full_prompt(system_prompt: str, body: str) -> str:
    return "\n\n".join([part for part in (system_prompt, body) if part])


def _build_sampling_params(
    max_new_tokens: int,
    *,
    custom_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "temperature": 0.0,
        "top_k": 1,
        "max_new_tokens": int(max_new_tokens),
        "min_new_tokens": 1,
        # "min_new_tokens": int(max_new_tokens),
        "ignore_eos": False,
    }
    if custom_params:
        params["custom_params"] = custom_params
    return params


# ---------------------------------------------------------------------------
# SGLang API calls (identical to chain3)
# ---------------------------------------------------------------------------

async def _post_json(
    session: aiohttp.ClientSession,
    method: str,
    url: str,
    *,
    timeout: aiohttp.ClientTimeout,
    json_body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, str]:
    async with session.request(method, url, json=json_body, timeout=timeout) as resp:
        return resp.status, await resp.text()


async def _flush_cache(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 1.0,
    max_wait_sec: float = 120.0,
) -> None:
    url = f"{base_url.rstrip('/')}/flush_cache"
    timeout = aiohttp.ClientTimeout(total=timeout_sec)
    waited = 0.0
    last_status: Any = None
    last_body = ""
    while waited <= max_wait_sec:
        try:
            status, body = await _post_json(session, "POST", url, timeout=timeout)
            if status == 200:
                return
            last_status = status
            last_body = body
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            last_status = "network_error"
            last_body = repr(e)
        await asyncio.sleep(poll_interval_sec)
        waited += poll_interval_sec
    raise RuntimeError(
        f"flush_cache failed after {max_wait_sec:.0f}s "
        f"(last={last_status}): {last_body[:300]}"
    )


async def _probe_prefix_lengths(
    session: aiohttp.ClientSession,
    base_url: str,
    unique_prompts: Dict[str, str],
    *,
    timeout_sec: float,
) -> Dict[str, int]:
    """Get token lengths for each unique extra_key prefix."""
    url = f"{base_url.rstrip('/')}/research/probe_prefix_retention"
    payload = {
        "items": [
            {"extra_key": key, "text": text}
            for key, text in unique_prompts.items()
            if text.strip()
        ]
    }
    timeout = _make_timeout(timeout_sec)
    status, body = await _post_json(session, "POST", url, timeout=timeout, json_body=payload)
    if status != 200:
        raise RuntimeError(f"probe_prefix_retention failed HTTP {status}: {body[:400]}")
    data = json.loads(body)
    if not data.get("success"):
        raise RuntimeError(f"probe_prefix_retention returned success=false: {data!r}")
    out: Dict[str, int] = {}
    for row in data.get("results", []):
        if isinstance(row, dict) and row.get("extra_key") is not None:
            out[str(row["extra_key"])] = int(row.get("total_tokens", 0) or 0)
    return out


async def _fetch_prefix_retention(
    session: aiohttp.ClientSession,
    base_url: str,
    unique_prompts: Dict[str, str],
    *,
    timeout_sec: float,
) -> Dict[str, Any]:
    try:
        url = f"{base_url.rstrip('/')}/research/probe_prefix_retention"
        payload = {
            "items": [
                {"extra_key": key, "text": text}
                for key, text in unique_prompts.items()
                if text.strip()
            ]
        }
        timeout = _make_timeout(timeout_sec)
        status, body = await _post_json(session, "POST", url, timeout=timeout, json_body=payload)
        if status != 200:
            raise RuntimeError(f"HTTP {status}: {body[:400]}")
        data = json.loads(body)
        if not data.get("success"):
            raise RuntimeError(f"success=false: {data!r}")
        raw = [row for row in data.get("results", []) if isinstance(row, dict)]
        total_prompt = sum(int(row.get("total_tokens", 0) or 0) for row in raw)
        total_matched = sum(int(row.get("matched_tokens", 0) or 0) for row in raw)
        per_agent: List[Dict[str, Any]] = []
        for row in raw:
            total = int(row.get("total_tokens", 0) or 0)
            matched = int(row.get("matched_tokens", 0) or 0)
            per_agent.append({
                "extra_key": row.get("extra_key"),
                "total_tokens": total,
                "matched_tokens": matched,
                "retained_ratio": (matched / total) if total > 0 else 0.0,
            })
        return {
            "per_agent": per_agent,
            "total_system_prompt_tokens": total_prompt,
            "retained_tokens": total_matched,
            "evicted_tokens": total_prompt - total_matched,
            "overall_retention_ratio": (
                total_matched / total_prompt if total_prompt > 0 else 0.0
            ),
        }
    except Exception as e:
        return {"error": repr(e)}


async def _reset_evict_stats(
    session: aiohttp.ClientSession,
    base_url: str,
    unique_prompts: Dict[str, str],
    *,
    timeout_sec: float,
) -> None:
    url = f"{base_url.rstrip('/')}/research/reset_evict_stats"
    payload = {
        "items": [
            {"extra_key": key, "text": text}
            for key, text in unique_prompts.items()
            if text.strip()
        ]
    }
    timeout = _make_timeout(timeout_sec)
    try:
        status, body = await _post_json(session, "POST", url, timeout=timeout, json_body=payload)
        if status != 200:
            raise RuntimeError(body[:300])
    except Exception as e:
        print(f"[warn] reset_evict_stats failed: {e!r}")


async def _fetch_evict_stats(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    timeout_sec: float,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/research/evict_stats"
    timeout = _make_timeout(timeout_sec)
    try:
        async with session.get(url, timeout=timeout) as resp:
            data = await resp.json()
        return data if isinstance(data, dict) else {}
    except Exception as e:
        return {"success": False, "error": repr(e)}


async def _warmup_prompts(
    session: aiohttp.ClientSession,
    base_url: str,
    unique_prompts: Dict[str, str],
    *,
    timeout_sec: float,
) -> None:
    """Warmup each unique prefix (not each DAG node)."""
    url = f"{base_url.rstrip('/')}/generate"
    warmup_timeout = _make_timeout(max(120.0, timeout_sec) if timeout_sec > 0 else 300.0)
    for key, sys_prompt in unique_prompts.items():
        text = (sys_prompt + _WARMUP_TAIL) if sys_prompt else _WARMUP_TAIL.strip()
        payload = {
            "text": text,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
            "stream": False,
            "extra_key": key,
        }
        # Retry up to 3 times on connection errors
        max_retries = 3
        for attempt in range(max_retries):
            try:
                status, body = await _post_json(session, "POST", url, timeout=warmup_timeout, json_body=payload)
                if status != 200:
                    raise RuntimeError(f"warmup {key} failed HTTP {status}: {body[:300]}")
                break  # Success
            except (aiohttp.ClientConnectionError, aiohttp.ClientOSError) as e:
                if attempt == max_retries - 1:
                    raise RuntimeError(f"warmup {key} failed after {max_retries} retries: {e}")
                # Wait before retry with exponential backoff
                await asyncio.sleep(2 ** attempt)


async def _probe_server_alive(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    timeout_sec: float,
) -> None:
    """Fail fast if the SGLang scheduler is wedged.

    A wedged scheduler keeps /metrics and /research/* responsive (served by the
    HTTP frontend) while never running a single batch, so every /generate hangs
    forever. Calibration (_probe_prefix_lengths) does NOT exercise /generate, so
    it cannot detect this. We send one tiny generation with a bounded timeout;
    if it does not come back, abort with an actionable message instead of
    silently dispatching the whole workload against a dead GPU.
    """
    url = f"{base_url.rstrip('/')}/generate"
    payload = {
        "text": "ping",
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 4},
        "stream": False,
    }
    probe_timeout = _make_timeout(timeout_sec if timeout_sec > 0 else 60.0)
    try:
        async with session.request("POST", url, json=payload, timeout=probe_timeout) as resp:
            status = resp.status
            body = await resp.text()
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        raise SystemExit(
            f"[fatal] /generate liveness probe did not return within "
            f"{timeout_sec if timeout_sec > 0 else 60.0:.0f}s ({e!r}).\n"
            f"        The scheduler at {base_url} is likely wedged "
            "(/metrics may still answer, GPU util ~0%).\n"
            "        Restart the SGLang server and retry."
        )
    if status != 200:
        raise SystemExit(
            f"[fatal] /generate liveness probe returned HTTP {status}: {body[:300]}"
        )
    print(f"[health] server liveness OK ({url})")


# ---------------------------------------------------------------------------
# Prometheus metrics (identical to chain3)
# ---------------------------------------------------------------------------

def _parse_prometheus_metrics(text: str) -> Dict[str, float]:
    target_metrics = {
        "sglang:num_running_reqs",
        "sglang:num_queue_reqs",
        "sglang:token_usage",
        "sglang:cache_hit_rate",
    }
    out: Dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        metric_name = parts[0].split("{", 1)[0]
        if metric_name not in target_metrics:
            continue
        try:
            out[metric_name] = float(parts[1])
        except ValueError:
            continue
    return out


async def _sample_metrics(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    stop_event: asyncio.Event,
    poll_interval_sec: float,
    timeout_sec: float,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/metrics"
    timeout = _make_timeout(timeout_sec)
    t0 = time.perf_counter()
    samples: List[Dict[str, Any]] = []
    errors: List[str] = []
    while not stop_event.is_set():
        ts = time.perf_counter() - t0
        try:
            async with session.get(url, timeout=timeout) as resp:
                body = await resp.text()
                if resp.status == 200:
                    parsed = _parse_prometheus_metrics(body)
                    if parsed:
                        samples.append({"t_sec": ts, **parsed})
                    else:
                        errors.append("metrics endpoint returned no target metrics")
                else:
                    errors.append(f"/metrics HTTP {resp.status}")
        except Exception as e:
            errors.append(repr(e))
        await asyncio.sleep(poll_interval_sec)
    return {"samples": samples, "errors": errors}


# ---------------------------------------------------------------------------
# /generate call (identical to chain3)
# ---------------------------------------------------------------------------

async def _generate_once(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    extra_key: str,
    text: str,
    max_new_tokens: int,
    timeout_sec: float,
    custom_params: Optional[Dict[str, Any]] = None,
    request_context: Optional[str] = None,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/generate"
    payload = {
        "text": text,
        "extra_key": extra_key,
        "sampling_params": _build_sampling_params(max_new_tokens, custom_params=custom_params),
        "stream": False,
    }
    timeout = _make_timeout(timeout_sec)
    context = request_context or f"extra_key={extra_key}"

    # Retry on connection errors (high QPS causes server to close idle connections)
    max_retries = 3
    for attempt in range(max_retries):
        try:
            start = time.perf_counter()
            status, body = await _post_json(session, "POST", url, timeout=timeout, json_body=payload)
            end = time.perf_counter()
            if status != 200:
                raise RuntimeError(
                    f"/generate HTTP {status} ({context}): {body[:500]}"
                )
            data = json.loads(body)
            if isinstance(data, dict) and data.get("error"):
                raise RuntimeError(f"/generate error ({context}): {data!r}")
            if not isinstance(data, dict):
                raise RuntimeError(
                    f"/generate expected dict ({context}), got {type(data).__name__}"
                )
            meta = data.get("meta_info", {}) or {}
            prompt_tokens = int(meta.get("prompt_tokens", 0) or 0)
            raw_cached = int(meta.get("cached_tokens", 0) or 0)
            cached_tokens = min(raw_cached, prompt_tokens)
            return {
                "text": str(data.get("text", "")),
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "completion_tokens": int(meta.get("completion_tokens", 0) or 0),
                "queue_time_sec": float(meta.get("queue_time", 0.0) or 0.0),
                "prefill_latency_ms": float(meta.get("prefill_latency", 0.0) or 0.0),
                "wall_time_sec": end - start,
            }
        except asyncio.TimeoutError as e:
            timeout_label = (
                f"{timeout_sec:g}s" if timeout_sec and timeout_sec > 0 else "disabled"
            )
            # Do not retry: the server may already have accepted this request,
            # and retrying would create an extra workflow call.
            raise RuntimeError(
                f"/generate timed out after {timeout_label} ({context})"
            ) from e
        except (aiohttp.ClientConnectionError, aiohttp.ClientOSError) as e:
            if attempt < max_retries - 1:
                await asyncio.sleep(1.0 * (attempt + 1))  # Exponential backoff: 1s, 2s
                continue
            # Final attempt failed
            raise RuntimeError(
                f"/generate connection failed after {max_retries} retries "
                f"({context}): {e}"
            ) from e
        except aiohttp.ClientError as e:
            raise RuntimeError(f"/generate client error ({context}): {e}") from e


# ---------------------------------------------------------------------------
# Summarization functions (chain3 style, but agent_ids is a parameter)
# ---------------------------------------------------------------------------

def _summarize_metric_samples(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    metric_names = [
        "sglang:num_running_reqs",
        "sglang:num_queue_reqs",
        "sglang:token_usage",
        "sglang:cache_hit_rate",
    ]
    out: Dict[str, Any] = {"sample_count": len(samples)}
    for name in metric_names:
        vals = [float(s[name]) for s in samples if name in s]
        out[name] = _stats(vals)
        if vals:
            out[f"{name}:peak"] = max(vals)
    return out


def _summarize_tasks(task_results: Sequence[TaskRunResult], wall_sec: float) -> Dict[str, Any]:
    jcts = [float(r.jct_seconds) for r in task_results]
    finish_offsets = [float(r.finish_offset_sec) for r in task_results]
    queue_times = [float(r.total_queue_time_sec) for r in task_results]
    total_prompt = sum(int(r.total_prompt_tokens) for r in task_results)
    total_cached = sum(int(r.total_cached_tokens) for r in task_results)
    total_actual_prefill = sum(int(r.total_actual_prefill_tokens) for r in task_results)
    total_decode = sum(int(r.total_decode_tokens) for r in task_results)
    return {
        "num_completed_tasks": len(task_results),
        "throughput_tasks_per_sec": (
            len(task_results) / wall_sec if wall_sec > 0 else float("nan")
        ),
        "makespan_seconds": wall_sec,
        "jct_seconds": _stats(jcts),
        "queue_time_seconds": _stats(queue_times),
        "prompt_tokens_total": total_prompt,
        "cached_tokens_total": total_cached,
        "actual_prefill_tokens_total": total_actual_prefill,
        "decode_tokens_total": total_decode,
        "actual_prefill_tokens_per_sec": (
            total_actual_prefill / wall_sec if wall_sec > 0 else float("nan")
        ),
        "decode_tokens_per_sec": total_decode / wall_sec if wall_sec > 0 else float("nan"),
        "overall_prompt_cache_hit_rate": (
            total_cached / total_prompt if total_prompt > 0 else float("nan")
        ),
        "first_task_completion_sec": min(finish_offsets) if finish_offsets else float("nan"),
    }


def _summarize_requests(
    request_results: Sequence[RequestRunResult],
    *,
    sys_prompt_lens: Dict[str, int],
    unique_extra_keys: List[str],
    wall_sec: float,
) -> Dict[str, Any]:
    per_agent: Dict[str, Dict[str, Any]] = {}
    sys_tokens_total = 0
    sys_hit_total = 0
    full_hits = 0
    partial_hits = 0
    misses = 0
    for ek in unique_extra_keys:
        subset = [r for r in request_results if r.extra_key == ek]
        sys_len = int(sys_prompt_lens.get(ek, 0) or 0)
        sys_total = sys_len * len(subset)
        sys_hit = sum(int(r.sys_prompt_hit_tokens) for r in subset)
        full = sum(1 for r in subset if r.sys_prompt_full_hit_request)
        partial = sum(1 for r in subset if r.sys_prompt_partial_hit_request)
        miss = sum(1 for r in subset if r.sys_prompt_miss_request)
        sys_tokens_total += sys_total
        sys_hit_total += sys_hit
        full_hits += full
        partial_hits += partial
        misses += miss
        per_agent[ek] = {
            "request_count": len(subset),
            "wall_time_sec": _stats([r.wall_time_sec for r in subset]),
            "queue_time_sec": _stats([r.queue_time_sec for r in subset]),
            "prefill_latency_ms": _stats([r.prefill_latency_ms for r in subset]),
            "prompt_tokens": _stats([float(r.prompt_tokens) for r in subset]),
            "cached_tokens": _stats([float(r.cached_tokens) for r in subset]),
            "completion_tokens": _stats([float(r.completion_tokens) for r in subset]),
            "sys_prompt_len_tokens": sys_len,
            "sys_prompt_tokens_total": sys_total,
            "sys_prompt_hit_tokens_total": sys_hit,
            "sys_prompt_token_hit_rate": (
                sys_hit / sys_total if sys_total > 0 else float("nan")
            ),
            "sys_prompt_full_hit_requests": full,
            "sys_prompt_partial_hit_requests": partial,
            "sys_prompt_miss_requests": miss,
        }
    return {
        "num_requests": len(request_results),
        "throughput_reqs_per_sec": (
            len(request_results) / wall_sec if wall_sec > 0 else float("nan")
        ),
        "wall_time_sec": _stats([r.wall_time_sec for r in request_results]),
        "queue_time_sec": _stats([r.queue_time_sec for r in request_results]),
        "prefill_latency_ms": _stats([r.prefill_latency_ms for r in request_results]),
        "prompt_tokens": _stats([float(r.prompt_tokens) for r in request_results]),
        "cached_tokens": _stats([float(r.cached_tokens) for r in request_results]),
        "completion_tokens": _stats([float(r.completion_tokens) for r in request_results]),
        "sys_prompt_tokens_total": sys_tokens_total,
        "sys_prompt_hit_tokens_total": sys_hit_total,
        "sys_prompt_token_hit_rate": (
            sys_hit_total / sys_tokens_total if sys_tokens_total > 0 else float("nan")
        ),
        "sys_prompt_full_hit_requests": full_hits,
        "sys_prompt_partial_hit_requests": partial_hits,
        "sys_prompt_miss_requests": misses,
        "per_agent": per_agent,
    }


def _aggregate_time_series(
    task_results: Sequence[TaskRunResult],
    request_results: Sequence[RequestRunResult],
    *,
    agent_chain: List[str],
    bin_sec: float,
    wall_sec: float,
) -> Dict[str, Any]:
    if bin_sec <= 0:
        raise ValueError("bin_sec must be > 0")
    max_t = max(
        [wall_sec]
        + [float(r.finish_offset_sec) for r in task_results]
        + [float(r.finish_offset_sec) for r in request_results]
    )
    num_bins = max(1, int(math.ceil(max_t / bin_sec)))
    task_counts = [0] * num_bins
    req_counts = [0] * num_bins
    req_counts_by_agent: Dict[str, List[int]] = {
        aid: [0] * num_bins for aid in agent_chain
    }

    for row in task_results:
        idx = min(num_bins - 1, max(0, int(row.finish_offset_sec // bin_sec)))
        task_counts[idx] += 1
    for row in request_results:
        idx = min(num_bins - 1, max(0, int(row.finish_offset_sec // bin_sec)))
        req_counts[idx] += 1
        if row.agent_id in req_counts_by_agent:
            req_counts_by_agent[row.agent_id][idx] += 1

    rows: List[Dict[str, Any]] = []
    cum_tasks = 0
    cum_reqs = 0
    for idx in range(num_bins):
        cum_tasks += task_counts[idx]
        cum_reqs += req_counts[idx]
        rows.append({
            "bin_idx": idx,
            "t_start_sec": idx * bin_sec,
            "t_end_sec": (idx + 1) * bin_sec,
            "task_goodput_tps": task_counts[idx] / bin_sec,
            "req_throughput_tps": req_counts[idx] / bin_sec,
            "req_throughput_by_agent_tps": {
                aid: req_counts_by_agent[aid][idx] / bin_sec
                for aid in agent_chain
            },
            "cumulative_tasks_completed": cum_tasks,
            "cumulative_reqs_completed": cum_reqs,
        })

    zero_prefix_sec = wall_sec
    for row in rows:
        if row["cumulative_tasks_completed"] > 0:
            zero_prefix_sec = float(row["t_start_sec"])
            break

    return {
        "bin_sec": bin_sec,
        "rows": rows,
        "zero_goodput_prefix_sec": zero_prefix_sec,
    }


# ---------------------------------------------------------------------------
# Core task runner
# ---------------------------------------------------------------------------

def _flatten_requests(task_results: Sequence[TaskRunResult]) -> List[RequestRunResult]:
    out: List[RequestRunResult] = []
    for task in task_results:
        out.extend(task.requests)
    return out


def _make_request_result(
    *,
    task_id: str,
    node_id: str,
    ek: str,
    turn_idx: int,
    arrival_offset: float,
    experiment_start_perf: float,
    admitted_at: float,
    finished_at: float,
    res: Dict[str, Any],
    sys_prompt_len: int,
) -> RequestRunResult:
    sys_prompt_hit_tokens = min(int(res["cached_tokens"]), sys_prompt_len)
    return RequestRunResult(
        task_id=task_id,
        agent_id=node_id,
        extra_key=ek,
        turn_idx=turn_idx,
        task_arrival_offset_sec=arrival_offset,
        admitted_offset_sec=admitted_at - experiment_start_perf,
        finish_offset_sec=finished_at - experiment_start_perf,
        work_time_sec=finished_at - admitted_at,
        wall_time_sec=float(res["wall_time_sec"]),
        queue_time_sec=float(res["queue_time_sec"]),
        prefill_latency_ms=float(res["prefill_latency_ms"]),
        prompt_tokens=int(res["prompt_tokens"]),
        cached_tokens=int(res["cached_tokens"]),
        actual_prefill_tokens=max(
            0, int(res["prompt_tokens"]) - int(res["cached_tokens"])
        ),
        completion_tokens=int(res["completion_tokens"]),
        sys_prompt_len_tokens=sys_prompt_len,
        sys_prompt_hit_tokens=sys_prompt_hit_tokens,
        sys_prompt_full_hit_request=(
            sys_prompt_len > 0 and sys_prompt_hit_tokens == sys_prompt_len
        ),
        sys_prompt_partial_hit_request=(
            sys_prompt_len > 0 and 0 < sys_prompt_hit_tokens < sys_prompt_len
        ),
        sys_prompt_miss_request=(sys_prompt_hit_tokens == 0),
    )


async def _run_single_task(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    task_id: str,
    user_query: str,
    agent_chain: List[str],
    extra_keys: Dict[str, str],
    system_prompts: Dict[str, str],
    sys_prompt_lens: Dict[str, int],
    max_new_tokens_by_agent: Dict[str, int],
    max_react_turns_by_agent: Dict[str, int],
    dag_steps: Dict[str, int],
    react_mode: str,
    tool_delay_params: Optional[Dict[str, Tuple[float, float]]],
    timeout_sec: float,
    experiment_start_perf: float,
) -> TaskRunResult:
    """Run a task through the agent chain sequentially.

    react_mode="none":  each agent does exactly one /generate (original behaviour).
    react_mode="mock":  each agent runs a ReAct loop up to its max_react_turns;
                        tool calls in model output are parsed and answered with
                        fixed-length mock observations.

    Every /generate request carries ``custom_params`` so the SGLang scheduler
    can access workflow identity, task age, and cumulative LLM service already
    spent in the current ReAct stage.
    """
    arrival_perf = time.perf_counter()
    arrival_offset = arrival_perf - experiment_start_perf
    # Wall-clock timestamp, matches scheduler's time.time() so the ours/topas
    # aging term computes a real wait (not a ~1.75e9 clock-base mismatch).
    task_arrival_time = time.time()
    current_input = f"[task_id={task_id}]\n{user_query}"
    req_rows: List[RequestRunResult] = []
    # Task-level attained service for the LAS scheduling policy: cumulative
    # completion tokens this task has generated across all prior hops/turns.
    task_attained_tokens = 0

    # TOPAS scheduler metadata: keep workflow-node and prefix-cache identities
    # separate. Multiple workflow nodes (Mike_1 ... Mike_5) intentionally share
    # the TeamLeader prefix cache, but predecessor lookahead must remain
    # stage-specific (for example, Alice depends on Mike_1 only).
    TOTAL_STAGES = len(agent_chain)
    successors_by_node = linear_successors(agent_chain)
    validate_workflow(agent_chain, successors_by_node, extra_keys)

    for node_id in agent_chain:
        ek = extra_keys[node_id]
        sys_prompt = system_prompts[node_id]
        sys_prompt_len = int(sys_prompt_lens.get(ek, 0) or 0)
        mnt = int(max_new_tokens_by_agent.get(node_id, 256))
        agent_max_turns = int(max_react_turns_by_agent.get(node_id, 1))
        dag_step = dag_steps.get(node_id, 0)

        if react_mode == "none":
            agent_max_turns = 1

        agent_context = current_input
        stage_elapsed_service_sec = 0.0

        for turn in range(agent_max_turns):
            is_final_turn = (turn == agent_max_turns - 1)
            prompt = _build_full_prompt(sys_prompt, agent_context)

            turn_max_tokens = mnt if is_final_turn else min(256, mnt)

            successor_bindings = workflow_successors(
                node_id,
                successors_by_node,
                extra_keys,
            )

            custom_params: Dict[str, Any] = {
                "task_id": task_id,
                "dag_step": dag_step,
                "total_stages": TOTAL_STAGES,
                "task_arrival_time": task_arrival_time,
                # Keep the legacy node-only field for existing consumers. TOPAS
                # uses workflow_node_id/workflow_successors to avoid conflating
                # a DAG node with its shared prefix-cache extra_key.
                "next_agent": legacy_next_agent(successor_bindings),
                "workflow_node_id": node_id,
                "workflow_successors": successor_bindings,
                "turn_idx": turn,
                # ReAct progress uses LLM service only. Tool delay is exogenous
                # and is intentionally not included in this cumulative value.
                "stage_elapsed": stage_elapsed_service_sec,
                # Attained service so far (tokens from earlier hops/turns of THIS
                # task), for the LAS scheduler. The current request has not been
                # served yet, so its own tokens are excluded by construction.
                "task_attained_tokens": task_attained_tokens,
            }

            admitted_at = time.perf_counter()
            res = await _generate_once(
                session,
                base_url,
                extra_key=ek,
                text=prompt,
                max_new_tokens=turn_max_tokens,
                timeout_sec=timeout_sec,
                custom_params=custom_params,
                request_context=(
                    f"task_id={task_id} node_id={node_id} "
                    f"turn_idx={turn} extra_key={ek}"
                ),
            )
            finished_at = time.perf_counter()
            req_rows.append(_make_request_result(
                task_id=task_id,
                node_id=node_id,
                ek=ek,
                turn_idx=turn,
                arrival_offset=arrival_offset,
                experiment_start_perf=experiment_start_perf,
                admitted_at=admitted_at,
                finished_at=finished_at,
                res=res,
                sys_prompt_len=sys_prompt_len,
            ))

            output_text = str(res["text"])
            task_attained_tokens += int(res["completion_tokens"])
            stage_elapsed_service_sec += max(
                0.0,
                float(res["wall_time_sec"]) - float(res["queue_time_sec"]),
            )

            if react_mode == "none" or is_final_turn:
                current_input = output_text
                break

            tool_calls, is_finished = _parse_tool_calls(output_text)
            if is_finished or not tool_calls:
                current_input = output_text
                break

            observations = "\n".join(
                _mock_observation(str(c.get("command_name", "unknown")))
                for c in tool_calls
            )

            if tool_delay_params is not None:
                # Per-tool frozen delays: sum each parsed tool call's
                # category-specific delay, deterministic by (task, turn, cmd).
                total_delay = 0.0
                for occ, c in enumerate(tool_calls):
                    total_delay += _frozen_tool_delay(
                        tool_delay_params,
                        task_id=task_id,
                        turn_idx=turn,
                        command_name=str(c.get("command_name", "unknown")),
                        occurrence=occ,
                    )
                if total_delay > 0.0:
                    await asyncio.sleep(total_delay)

            agent_context = (
                agent_context
                + "\n" + output_text
                + "\n" + observations + "\n"
            )

    finish_offset = req_rows[-1].finish_offset_sec if req_rows else arrival_offset
    total_prompt = sum(r.prompt_tokens for r in req_rows)
    total_cached = sum(r.cached_tokens for r in req_rows)
    total_actual_prefill = sum(r.actual_prefill_tokens for r in req_rows)
    total_decode = sum(r.completion_tokens for r in req_rows)
    total_queue = sum(r.queue_time_sec for r in req_rows)
    return TaskRunResult(
        task_id=task_id,
        arrival_offset_sec=arrival_offset,
        finish_offset_sec=finish_offset,
        jct_seconds=finish_offset - arrival_offset,
        total_prompt_tokens=total_prompt,
        total_cached_tokens=total_cached,
        total_actual_prefill_tokens=total_actual_prefill,
        total_decode_tokens=total_decode,
        total_queue_time_sec=total_queue,
        request_count=len(req_rows),
        requests=req_rows,
    )


# ---------------------------------------------------------------------------
# QPS experiment (chain3 structure)
# ---------------------------------------------------------------------------

_METRICS_POLL_SEC = 0.2
_TIME_BIN_SEC = 1.0


async def run_qps_experiment(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    qps: float,
    dataset_rows: List[Tuple[str, str]],
    agent_chain: List[str],
    extra_keys: Dict[str, str],
    system_prompts: Dict[str, str],
    unique_prompts: Dict[str, str],
    sys_prompt_lens: Dict[str, int],
    max_new_tokens_by_agent: Dict[str, int],
    max_react_turns_by_agent: Dict[str, int],
    dag_steps: Dict[str, int],
    react_mode: str,
    tool_delay_params: Optional[Dict[str, Tuple[float, float]]],
    timeout_sec: float,
) -> Dict[str, Any]:
    await _flush_cache(session, base_url, timeout_sec=min(30.0, timeout_sec if timeout_sec > 0 else 30.0))
    await _reset_evict_stats(session, base_url, unique_prompts, timeout_sec=max(30.0, timeout_sec))
    # await _warmup_prompts(session, base_url, unique_prompts, timeout_sec=timeout_sec)

    stop_event = asyncio.Event()
    sampler_task = asyncio.create_task(
        _sample_metrics(
            session,
            base_url,
            stop_event=stop_event,
            poll_interval_sec=_METRICS_POLL_SEC,
            timeout_sec=min(10.0, timeout_sec) if timeout_sec > 0 else 10.0,
        )
    )

    experiment_start_perf = time.perf_counter()
    inter_arrival = 1.0 / qps if qps > 0 else 0.0
    task_futures: List[asyncio.Task[TaskRunResult]] = []
    task_ids: List[str] = []
    sampler_result: Optional[Dict[str, Any]] = None
    failed = False
    try:
        for idx, (tid, uq) in enumerate(dataset_rows):
            if idx > 0 and inter_arrival > 0:
                await asyncio.sleep(inter_arrival)
            task_ids.append(tid)
            task_futures.append(
                asyncio.create_task(
                    _run_single_task(
                        session,
                        base_url,
                        task_id=tid,
                        user_query=uq,
                        agent_chain=agent_chain,
                        extra_keys=extra_keys,
                        system_prompts=system_prompts,
                        sys_prompt_lens=sys_prompt_lens,
                        max_new_tokens_by_agent=max_new_tokens_by_agent,
                        max_react_turns_by_agent=max_react_turns_by_agent,
                        dag_steps=dag_steps,
                        react_mode=react_mode,
                        tool_delay_params=tool_delay_params,
                        timeout_sec=timeout_sec,
                        experiment_start_perf=experiment_start_perf,
                    )
                )
            )

        task_results = await asyncio.gather(*task_futures)
        wall_sec = time.perf_counter() - experiment_start_perf
    except BaseException as e:
        failed = True
        pending_task_ids = [
            task_id
            for task_id, task in zip(task_ids, task_futures)
            if not task.done()
        ]
        for task in task_futures:
            if not task.done():
                task.cancel()
        if task_futures:
            await asyncio.gather(*task_futures, return_exceptions=True)
        if not isinstance(e, Exception):
            raise
        pending_label = ", ".join(pending_task_ids) or "none"
        raise RuntimeError(
            f"qps={qps:g} task execution failed; pending task_ids: {pending_label}"
        ) from e
    finally:
        stop_event.set()
        if failed and not sampler_task.done():
            sampler_task.cancel()
        try:
            sampler_result = await sampler_task
        except asyncio.CancelledError:
            if not failed:
                raise

    assert sampler_result is not None

    request_results = _flatten_requests(task_results)
    unique_extra_keys = sorted(unique_prompts.keys())
    task_summary = _summarize_tasks(task_results, wall_sec)
    request_summary = _summarize_requests(
        request_results,
        sys_prompt_lens=sys_prompt_lens,
        unique_extra_keys=unique_extra_keys,
        wall_sec=wall_sec,
    )
    time_series = _aggregate_time_series(
        task_results, request_results,
        agent_chain=agent_chain, bin_sec=_TIME_BIN_SEC, wall_sec=wall_sec,
    )
    evict_stats = await _fetch_evict_stats(session, base_url, timeout_sec=10.0)
    topas_overhead = (
        evict_stats.get("topas_overhead", {})
        if isinstance(evict_stats, dict)
        else {}
    )
    prefix_retention = await _fetch_prefix_retention(
        session, base_url, unique_prompts, timeout_sec=10.0,
    )

    return {
        "qps": qps,
        "num_tasks": len(dataset_rows),
        "max_new_tokens_by_agent": max_new_tokens_by_agent,
        "makespan_seconds": wall_sec,
        "task_summary": task_summary,
        "request_summary": request_summary,
        "time_series": time_series,
        "starvation_summary": {
            "first_task_completion_sec": task_summary.get("first_task_completion_sec"),
            "zero_goodput_prefix_sec": time_series.get("zero_goodput_prefix_sec"),
            "req_throughput_tasks_prefix_window": request_summary.get(
                "throughput_reqs_per_sec"
            ),
            "jct_p95_sec": task_summary.get("jct_seconds", {}).get("p95"),
            "jct_p99_sec": task_summary.get("jct_seconds", {}).get("p99"),
        },
        "metrics_summary": _summarize_metric_samples(sampler_result["samples"]),
        "metrics_samples": sampler_result["samples"],
        "metrics_errors": sampler_result["errors"],
        "evict_stats": evict_stats,
        "topas_overhead": topas_overhead,
        "prefix_retention": prefix_retention,
        "per_task": [asdict(r) for r in task_results],
        "per_request": [asdict(r) for r in request_results],
    }


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def _print_per_agent_evict_reload(evict_stats: Dict[str, Any]) -> None:
    if not isinstance(evict_stats, dict):
        return
    per_agent = evict_stats.get("per_agent")
    if not isinstance(per_agent, dict) or not per_agent:
        return
    print("  [sys-prompt per-agent evict / reload]")
    for ek in sorted(per_agent.keys()):
        st = per_agent[ek] or {}
        print(
            f"    {ek:<16} "
            f"evict_events={int(st.get('sys_prompt_evicted_events', 0)):>4d} "
            f"evict_tokens={int(st.get('sys_prompt_evicted_tokens', 0)):>7d} "
            f"reload_events={int(st.get('sys_prompt_reload_events', 0)):>4d} "
            f"reload_tokens={int(st.get('sys_prompt_reload_tokens', 0)):>7d} "
            f"sys_len={int(st.get('sys_prompt_len', 0)):>5d}"
        )


def _print_topas_overhead(stats: Dict[str, Any]) -> None:
    if not isinstance(stats, dict) or not stats.get("enabled"):
        return
    print(
        "  [topas overhead] "
        f"decisions={int(stats.get('decision_count', 0))} "
        f"reuse={float(stats.get('reused_ratio', 0.0)):.3f} "
        f"mean_wall={float(stats.get('mean_wall_ms', 0.0)):.3f}ms "
        f"p95_wall={float(stats.get('p95_wall_ms', 0.0)):.3f}ms "
        f"cpu_total={float(stats.get('total_cpu_ms', 0.0)):.3f}ms "
        f"evals/decision={float(stats.get('mean_candidate_evaluations', 0.0)):.2f}"
    )


def _print_summary(result: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print("Multi-Agent Chain Experiment Summary")
    print("=" * 80)
    calib = result.get("calibration", {})
    print(f"System prompt lengths    : {calib.get('sys_prompt_lens', {})}")
    print(f"Agent chain              : {calib.get('agent_chain', [])}")
    print(f"Unique extra_keys        : {calib.get('unique_extra_keys', [])}")
    print("-" * 80)
    for qps_key in sorted(result.get("by_qps", {}), key=lambda x: float(x)):
        row = result["by_qps"][qps_key]
        task_s = row["task_summary"]
        req_s = row["request_summary"]
        starve = row["starvation_summary"]
        print(
            f"qps={qps_key:>5}  "
            f"task_tp={task_s['throughput_tasks_per_sec']:.3f}  "
            f"req_tp={req_s['throughput_reqs_per_sec']:.3f}  "
            f"zero_goodput_prefix={starve['zero_goodput_prefix_sec']:.3f}s  "
            f"jct_p95={starve['jct_p95_sec']:.3f}s  "
            f"jct_p99={starve['jct_p99_sec']:.3f}s"
        )
        _print_per_agent_evict_reload(row.get("evict_stats", {}))
        _print_topas_overhead(row.get("topas_overhead", {}))
    print("=" * 80)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def run_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    timeout_sec = args.timeout_sec
    react_mode = args.react_mode
    tool_delay_params = _load_tool_delay_profile(
        getattr(args, "tool_delay_profile", None)
    )
    agent_chain, extra_keys, unique_prompts, max_new_tokens, max_react_turns, dag_steps = _load_workflow()
    dataset_rows = _load_dataset(Path(args.dataset))

    system_prompts: Dict[str, str] = {}
    for node_id in agent_chain:
        ek = extra_keys[node_id]
        system_prompts[node_id] = unique_prompts[ek]

    print(f"[workflow] chain: {' -> '.join(agent_chain)}")
    print(f"[workflow] unique prefixes: {sorted(unique_prompts.keys())}")
    print(f"[workflow] react_mode={react_mode}")
    if react_mode != "none":
        print(f"[workflow] max_react_turns per agent: {max_react_turns}")
    if tool_delay_params is not None:
        print(f"[workflow] tool_delay categories: {sorted(tool_delay_params.keys())} (frozen per task+turn)")
    print(f"[dataset] {len(dataset_rows)} tasks from {args.dataset}")

    async with aiohttp.ClientSession(timeout=_make_timeout(timeout_sec)) as session:
        # Get system prompt token lengths from server
        sys_prompt_lens = await _probe_prefix_lengths(
            session, args.base_url, unique_prompts, timeout_sec=timeout_sec,
        )
        print(f"[calibration] system prompt token lengths: {sys_prompt_lens}")

        # Fail fast if the scheduler is wedged: calibration above only hits
        # /research/* (frontend), so a dead scheduler would still pass it and
        # then silently hang every task. One bounded /generate catches that.
        await _probe_server_alive(
            session, args.base_url, timeout_sec=args.health_timeout_sec,
        )

        all_results: Dict[str, Any] = {
            "experiment_meta": {
                "base_url": args.base_url,
                "dataset": args.dataset,
                "qps_list": _parse_float_list(args.qps_list),
                "num_tasks": len(dataset_rows),
                "agent_chain": agent_chain,
                "extra_keys": extra_keys,
                "max_new_tokens": max_new_tokens,
                "dag_steps": dag_steps,
                "react_mode": react_mode,
                "max_react_turns": max_react_turns,
                "tool_delay_profile": getattr(args, "tool_delay_profile", None),
                "tool_delay_params": (
                    {k: list(v) for k, v in tool_delay_params.items()}
                    if tool_delay_params else None
                ),
            },
            "calibration": {
                "sys_prompt_lens": sys_prompt_lens,
                "agent_chain": agent_chain,
                "unique_extra_keys": sorted(unique_prompts.keys()),
            },
            "by_qps": {},
        }

        for qps in _parse_float_list(args.qps_list):
            print(f"\n[run] qps={qps:g} tasks={len(dataset_rows)}")
            summary = await run_qps_experiment(
                session,
                args.base_url,
                qps=qps,
                dataset_rows=dataset_rows,
                agent_chain=agent_chain,
                extra_keys=extra_keys,
                system_prompts=system_prompts,
                unique_prompts=unique_prompts,
                sys_prompt_lens=sys_prompt_lens,
                max_new_tokens_by_agent=max_new_tokens,
                max_react_turns_by_agent=max_react_turns,
                dag_steps=dag_steps,
                react_mode=react_mode,
                tool_delay_params=tool_delay_params,
                timeout_sec=timeout_sec,
            )
            all_results["by_qps"][str(qps)] = summary

            # Checkpoint immediately after each QPS completes
            if hasattr(args, 'result_dir'):
                result_dir = Path(args.result_dir).resolve()
                result_dir.mkdir(parents=True, exist_ok=True)
                out_json = result_dir / f"summary_qps_{qps}.json"
                with out_json.open("w", encoding="utf-8") as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
                print(f"  → checkpoint written to: {out_json}")

            first_done = summary["starvation_summary"].get("first_task_completion_sec")
            zero_prefix = summary["starvation_summary"].get("zero_goodput_prefix_sec")
            req_tp = summary["request_summary"].get("throughput_reqs_per_sec")
            jct_p95 = summary["task_summary"].get("jct_seconds", {}).get("p95")
            print(
                f"  first_task_completion_sec={first_done:.3f} "
                f"zero_goodput_prefix_sec={zero_prefix:.3f} "
                f"req_tp={req_tp:.3f} jct_p95={jct_p95:.3f}"
            )
            _print_per_agent_evict_reload(summary.get("evict_stats", {}))

        return all_results


def _plot_jct_vs_qps(
    out_path: Path,
    *,
    result: Dict[str, Any],
) -> Optional[str]:
    """Plot mean/median/p95 JCT against QPS."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        return f"matplotlib unavailable: {e!r}"

    rows: List[Tuple[float, Dict[str, Any]]] = []
    for qps_key, summary in result.get("by_qps", {}).items():
        rows.append((float(qps_key), summary))
    rows.sort(key=lambda item: item[0])
    if not rows:
        return "no qps results to plot"

    qps_values = [qps for qps, _ in rows]
    mean_jct = [
        float(summary["task_summary"]["jct_seconds"]["mean"])
        for _, summary in rows
    ]
    median_jct = [
        float(summary["task_summary"]["jct_seconds"]["median"])
        for _, summary in rows
    ]
    p95_jct = [
        float(summary["task_summary"]["jct_seconds"]["p95"])
        for _, summary in rows
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(qps_values, mean_jct, marker="o", linewidth=2.2, label="mean JCT")
    ax.plot(qps_values, median_jct, marker="s", linewidth=1.6, label="median JCT")
    ax.plot(qps_values, p95_jct, marker="^", linewidth=1.6, label="p95 JCT")
    ax.set_xlabel("QPS")
    ax.set_ylabel("JCT (sec)")
    ax.set_title("JCT vs QPS (MetaGPT workflow)")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-agent chain experiment (MetaGPT workflow).",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:30002")
    parser.add_argument(
        "--dataset",
        default=str(_DEFAULT_DATASET),
        help="Task dataset JSON path.",
    )
    parser.add_argument(
        "--qps-list",
        default="0.0175",
        help="Comma-separated QPS values.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=_DEFAULT_REQUEST_TIMEOUT_SEC,
        help=(
            "Per-request client-side total timeout (default: 3600s). <= 0 "
            "explicitly disables it. The startup liveness probe always uses a "
            "bounded timeout regardless of this value."
        ),
    )
    parser.add_argument(
        "--health-timeout-sec",
        type=float,
        default=60.0,
        help=(
            "Bound for the startup /generate liveness probe. If the server does "
            "not return a trivial generation within this many seconds, abort "
            "with a clear error instead of dispatching the whole workload."
        ),
    )
    parser.add_argument(
        "--react-mode",
        choices=("none", "mock"),
        default="mock",
        help=(
            "none = single-shot per agent (fixed decode, controlled experiment); "
            "mock = ReAct loop with parsed tool calls and mock observations "
            "(per-agent max_react_turns from _NODE_SPEC)."
        ),
    )
    parser.add_argument(
        "--tool-delay-profile",
        default=str(_ROOT / "research_testbed" / "tool_delay_profile.json"),
        help=(
            "Path to tool_delay_profile.json (from analyze_tool_latency.py). "
            "Default: research_testbed/tool_delay_profile.json. "
            "With --react-mode=mock, each tool-call turn sleeps for a "
            "deterministic duration derived from the fitted lognormal "
            "distribution per tool category."
        ),
    )
    parser.add_argument(
        "--result-dir",
        default=str(_ROOT / "research_testbed" / "results" / "finallow_new"/"topas_10_0"),
    )
    args = parser.parse_args()

    result_dir = Path(args.result_dir).resolve()
    result_dir.mkdir(parents=True, exist_ok=True)

    result = asyncio.run(run_experiment(args))
    _print_summary(result)

    for qps_key, summary in result["by_qps"].items():
        out_json = result_dir / f"summary_qps_{qps_key}.json"
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_path = result_dir / "mean_jct_vs_qps.png"
    plot_error = _plot_jct_vs_qps(plot_path, result=result)
    if plot_error:
        result["plot_warning"] = plot_error
    else:
        result["jct_vs_qps_plot_path"] = str(plot_path)

    summary_all_path = result_dir / "summary_all_qps.json"
    with summary_all_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nAll results written to: {summary_all_path}")
    if plot_error:
        print(f"[warn] JCT-vs-QPS plot skipped: {plot_error}")
    else:
        print(f"JCT-vs-QPS plot written to: {plot_path}")


if __name__ == "__main__":
    main()
