#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Four-agent DAG benchmark with diamond (fork-in + fork-out) topology.

Goal:
  - Build an A -> (B, C) -> D workflow to test DAG scheduling vs pure chains.
  - Fork: Agent A outputs to both B and C in parallel (no dependency between B/C).
  - Join: Agent D waits for BOTH B and C to complete before starting.
  - Keep the workload small enough to iterate quickly (default max_tasks=50).

Design choices:
  - Every task is a diamond DAG: agentA → agentB ↘
                                              ↘→ agentD
                                   agentA → agentC ↗
  - System prompts are synthetically calibrated to a target prefix length
    (default ~= 6000 tokens / agent).
  - The source query is calibrated to a short suffix budget
    (default ~= 20 tokens including the unique task tag).
  - Each agent generates a fixed-length completion (default 512 tokens).
  - Time-series outputs are aggregated in fixed-width bins (default 1 second).

Example:
  python research_testbed/test_dag4_diamond.py \
      --base-url http://127.0.0.1:30000 \
      --qps-list 0.1,0.15 \
      --max-tasks 50
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    import aiohttp
except ImportError as e:  # pragma: no cover
    raise SystemExit("pip install aiohttp") from e

from research_testbed.topas_workflow import (
    legacy_next_agent,
    validate_workflow,
    workflow_successors,
)


KV_BUDGET_TOKENS = 18209
AGENT_IDS = ("agentA", "agentB", "agentC", "agentD")
DAG_EDGES: Dict[str, List[str]] = {
    "agentA": ["agentB", "agentC"],
    "agentB": ["agentD"],
    "agentC": ["agentD"],
    "agentD": [],
}
PREFIX_BY_NODE: Dict[str, str] = {agent_id: agent_id for agent_id in AGENT_IDS}
validate_workflow(AGENT_IDS, DAG_EDGES, PREFIX_BY_NODE)
_WARMUP_TAIL = "\n\n[warmup_ping]"
_QUERY_FILLER = "alpha beta gamma delta epsilon "
_PROMPT_FILLER = (
    "You are operating inside a tightly constrained multi-agent serving benchmark. "
    "All outputs must remain deterministic, auditable, and stable across retries. "
    "Reason explicitly about cache residency, request ordering, queue growth, "
    "decode overlap, retained prefixes, and the risk that hit-biased scheduling "
    "keeps partially completed workflows from reaching their final stage."
)
_ROLE_NAMES = {
    "agentA": "SourcePlanner",
    "agentB": "ParallelAnalyzerLeft",
    "agentC": "ParallelAnalyzerRight",
    "agentD": "FinalSynthesizer",
}

# ReAct 模式：模拟工具调用返回的 Observation 文本
_OBSERVATION_FILLER = (
    "Tool execution completed successfully. Status=OK. "
    "The intermediate result has been validated against the constraint set. "
    "Confidence=0.95, latency_ms=12, memory_within_bounds=true. "
    "Proceed to the next reasoning step with the updated context. "
)


def _build_observation_text(target_tokens: int) -> str:
    """构造大约 target_tokens 个 token 的模拟 Observation 文本。

    粗略按 1 token ≈ 4 chars 估算。
    """
    target_chars = max(20, target_tokens * 4)
    repeats = target_chars // len(_OBSERVATION_FILLER) + 1
    return (_OBSERVATION_FILLER * repeats)[:target_chars]


@dataclass(frozen=True)
class PromptSpec:
    agent_id: str
    role_name: str
    repeats: int


@dataclass
class RequestRunResult:
    task_id: str
    agent_id: str
    turn_idx: int              # ReAct 轮次索引 (0-based)，单轮模式恒为 0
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


def _make_timeout(sec: Optional[float]) -> aiohttp.ClientTimeout:
    if sec is None or sec <= 0:
        return aiohttp.ClientTimeout(total=None)
    return aiohttp.ClientTimeout(total=float(sec))


def _parse_float_list(text: str) -> List[float]:
    vals: List[float] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(float(part))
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


def _generate_system_prompt(spec: PromptSpec) -> str:
    header = (
        f"You are Agent {spec.agent_id} acting as the {spec.role_name} in a "
        "controlled forward-starvation benchmark.\n"
        "=== EXPERIMENT RULES ===\n"
        "Use deterministic wording, minimize stylistic variation, and keep the "
        "generation long and stable when asked.\n"
        "You MUST output an identity header as the very first line with this exact format:\n"
        f"[task_id=<TASK_ID>][agent_id={spec.agent_id}][nonce=<TASK_ID>_{spec.agent_id}]\n"
        "Derive <TASK_ID> from the latest [task_id=...] token present in the input context.\n"
        "Do not output any character before the header line, including spaces, bullets, "
        "or punctuation.\n"
        "Do not add explanatory text on the first line; only the exact header format is allowed.\n"
    )
    body = "\n\n".join([_PROMPT_FILLER] * spec.repeats)
    return header + "\n\n" + body


def _build_prompt_specs(repeats: Dict[str, int]) -> Dict[str, PromptSpec]:
    return {
        aid: PromptSpec(agent_id=aid, role_name=_ROLE_NAMES[aid], repeats=int(repeats[aid]))
        for aid in AGENT_IDS
    }


def _build_query_text(target_chars: int, task_id: str) -> str:
    tag = (
        f"[task_id={task_id}] "
        "[instruction=continue_the_chain_deterministically] "
    )
    remaining = max(0, target_chars - len(tag))
    body = (_QUERY_FILLER * (remaining // len(_QUERY_FILLER) + 1))[:remaining]
    return tag + body


def _build_full_prompt(system_prompt: str, body: str) -> str:
    return "\n\n".join([part for part in (system_prompt, body) if part])


def _build_sampling_params(max_new_tokens: int, custom_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    params = {
        "temperature": 0.0,
        "top_k": 1,
        "max_new_tokens": int(max_new_tokens),
        "min_new_tokens": int(max_new_tokens),
        "ignore_eos": True,
    }
    if custom_params:
        params["custom_params"] = custom_params
    return params


async def _post_json(
    session: aiohttp.ClientSession,
    method: str,
    url: str,
    *,
    timeout: aiohttp.ClientTimeout,
    json_body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, str]:
    last_error: Optional[BaseException] = None
    for attempt in range(4):
        try:
            async with session.request(method, url, json=json_body, timeout=timeout) as resp:
                return resp.status, await resp.text()
        except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionResetError) as exc:
            last_error = exc
            if attempt == 3:
                break
            await asyncio.sleep(1.0 * (attempt + 1))
    assert last_error is not None
    raise last_error


def _checkpoint_qps_result(args: argparse.Namespace, qps_key: str, summary: Dict[str, Any]) -> None:
    result_dir = Path(args.result_dir).resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    out_json = result_dir / f"summary_qps_{qps_key}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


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
    system_prompts: Dict[str, str],
    *,
    timeout_sec: float,
) -> Dict[str, int]:
    url = f"{base_url.rstrip('/')}/research/probe_prefix_retention"
    payload = {
        "items": [
            {"extra_key": key, "text": text}
            for key, text in system_prompts.items()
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


async def _fetch_probe_results(
    session: aiohttp.ClientSession,
    base_url: str,
    system_prompts: Dict[str, str],
    *,
    timeout_sec: float,
) -> List[Dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/research/probe_prefix_retention"
    payload = {
        "items": [
            {"extra_key": key, "text": text}
            for key, text in system_prompts.items()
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
    return [row for row in data.get("results", []) if isinstance(row, dict)]


async def _fetch_prefix_retention(
    session: aiohttp.ClientSession,
    base_url: str,
    system_prompts: Dict[str, str],
    *,
    timeout_sec: float,
) -> Dict[str, Any]:
    try:
        raw = await _fetch_probe_results(
            session, base_url, system_prompts, timeout_sec=timeout_sec
        )
        total_prompt = sum(int(row.get("total_tokens", 0) or 0) for row in raw)
        total_matched = sum(int(row.get("matched_tokens", 0) or 0) for row in raw)
        per_agent: List[Dict[str, Any]] = []
        for row in raw:
            total = int(row.get("total_tokens", 0) or 0)
            matched = int(row.get("matched_tokens", 0) or 0)
            per_agent.append(
                {
                    "extra_key": row.get("extra_key"),
                    "total_tokens": total,
                    "matched_tokens": matched,
                    "retained_ratio": (matched / total) if total > 0 else 0.0,
                }
            )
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
    system_prompts: Dict[str, str],
    *,
    timeout_sec: float,
) -> None:
    url = f"{base_url.rstrip('/')}/research/reset_evict_stats"
    payload = {
        "items": [
            {"extra_key": key, "text": text}
            for key, text in system_prompts.items()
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
    system_prompts: Dict[str, str],
    keys: Iterable[str],
    *,
    timeout_sec: float,
) -> None:
    url = f"{base_url.rstrip('/')}/generate"
    timeout = _make_timeout(timeout_sec)
    for key in keys:
        sys_prompt = system_prompts[key]
        text = (sys_prompt + _WARMUP_TAIL) if sys_prompt else _WARMUP_TAIL.strip()
        payload = {
            "text": text,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
            "stream": False,
            "extra_key": key,
        }
        status, body = await _post_json(session, "POST", url, timeout=timeout, json_body=payload)
        if status != 200:
            raise RuntimeError(f"warmup {key} failed HTTP {status}: {body[:300]}")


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


async def _generate_once(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    extra_key: str,
    text: str,
    max_new_tokens: int,
    timeout_sec: float,
    custom_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/generate"
    payload = {
        "text": text,
        "extra_key": extra_key,
        "sampling_params": _build_sampling_params(max_new_tokens, custom_params=custom_params),
        "stream": False,
    }
    timeout = _make_timeout(timeout_sec)
    start = time.perf_counter()
    status, body = await _post_json(session, "POST", url, timeout=timeout, json_body=payload)
    end = time.perf_counter()
    if status != 200:
        raise RuntimeError(f"/generate HTTP {status}: {body[:500]}")
    data = json.loads(body)
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"/generate error: {data!r}")
    if not isinstance(data, dict):
        raise RuntimeError(f"/generate expected dict, got {type(data).__name__}")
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


async def _calibrate_prompt_repeats(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    target_tokens: int,
    tolerance: int,
    initial_repeats: int,
    timeout_sec: float,
    max_rounds: int = 6,
) -> Tuple[Dict[str, str], Dict[str, int], Dict[str, Any]]:
    repeats = {aid: initial_repeats for aid in AGENT_IDS}
    history: List[Dict[str, Any]] = []
    for _ in range(max_rounds):
        specs = _build_prompt_specs(repeats)
        prompts = {key: _generate_system_prompt(spec) for key, spec in specs.items()}
        lens = await _probe_prefix_lengths(
            session, base_url, prompts, timeout_sec=timeout_sec
        )
        history.append({"repeats": dict(repeats), "lengths": dict(lens)})
        if lens and all(
            abs(int(lens.get(key, 0)) - target_tokens) <= tolerance for key in AGENT_IDS
        ):
            return prompts, lens, {"history": history, "rounds": len(history)}
        for key in AGENT_IDS:
            measured = int(lens.get(key, 0) or 0)
            if measured <= 0:
                continue
            ratio = target_tokens / float(measured)
            estimated = max(1, int(round(repeats[key] * ratio)))
            if estimated == repeats[key]:
                estimated += 1 if measured < target_tokens else -1
                estimated = max(1, estimated)
            repeats[key] = estimated
    specs = _build_prompt_specs(repeats)
    prompts = {key: _generate_system_prompt(spec) for key, spec in specs.items()}
    lens = await _probe_prefix_lengths(session, base_url, prompts, timeout_sec=timeout_sec)
    history.append({"repeats": dict(repeats), "lengths": dict(lens)})
    return prompts, lens, {"history": history, "rounds": len(history)}


async def _measure_query_tokens(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    system_prompt: str,
    system_prompt_len: int,
    query_chars: int,
    timeout_sec: float,
) -> int:
    query = _build_query_text(query_chars, "calib")
    prompt = _build_full_prompt(system_prompt, query)
    res = await _generate_once(
        session,
        base_url,
        extra_key="agentA",
        text=prompt,
        max_new_tokens=1,
        timeout_sec=timeout_sec,
    )
    return max(0, int(res["prompt_tokens"]) - int(system_prompt_len))


async def _calibrate_query_chars(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    system_prompts: Dict[str, str],
    system_prompt_lens: Dict[str, int],
    target_tokens: int,
    tolerance: int,
    initial_chars: int,
    timeout_sec: float,
    max_rounds: int = 6,
) -> Tuple[int, int, Dict[str, Any]]:
    query_chars = initial_chars
    history: List[Dict[str, Any]] = []
    for _ in range(max_rounds):
        measured = await _measure_query_tokens(
            session,
            base_url,
            system_prompt=system_prompts["agentA"],
            system_prompt_len=system_prompt_lens["agentA"],
            query_chars=query_chars,
            timeout_sec=timeout_sec,
        )
        history.append({"query_chars": query_chars, "measured_query_tokens": measured})
        if abs(measured - target_tokens) <= tolerance:
            return query_chars, measured, {"history": history, "rounds": len(history)}
        if measured <= 0:
            query_chars += 32
            continue
        ratio = target_tokens / float(measured)
        next_chars = max(32, int(round(query_chars * ratio)))
        if next_chars == query_chars:
            next_chars += 16 if measured < target_tokens else -16
            next_chars = max(32, next_chars)
        query_chars = next_chars
    measured = await _measure_query_tokens(
        session,
        base_url,
        system_prompt=system_prompts["agentA"],
        system_prompt_len=system_prompt_lens["agentA"],
        query_chars=query_chars,
        timeout_sec=timeout_sec,
    )
    history.append({"query_chars": query_chars, "measured_query_tokens": measured})
    return query_chars, measured, {"history": history, "rounds": len(history)}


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
    system_prompt_lens: Dict[str, int],
    wall_sec: float,
) -> Dict[str, Any]:
    per_agent: Dict[str, Dict[str, Any]] = {}
    sys_tokens_total = 0
    sys_hit_total = 0
    full_hits = 0
    partial_hits = 0
    misses = 0
    for aid in AGENT_IDS:
        subset = [r for r in request_results if r.agent_id == aid]
        sys_len = int(system_prompt_lens.get(aid, 0) or 0)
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
        per_agent[aid] = {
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
    task_counts = [0 for _ in range(num_bins)]
    req_counts = [0 for _ in range(num_bins)]
    req_counts_by_agent: Dict[str, List[int]] = {
        aid: [0 for _ in range(num_bins)] for aid in AGENT_IDS
    }

    for row in task_results:
        idx = min(num_bins - 1, max(0, int(row.finish_offset_sec // bin_sec)))
        task_counts[idx] += 1
    for row in request_results:
        idx = min(num_bins - 1, max(0, int(row.finish_offset_sec // bin_sec)))
        req_counts[idx] += 1
        req_counts_by_agent[row.agent_id][idx] += 1

    rows: List[Dict[str, Any]] = []
    cum_tasks = 0
    cum_reqs = 0
    for idx in range(num_bins):
        cum_tasks += task_counts[idx]
        cum_reqs += req_counts[idx]
        rows.append(
            {
                "bin_idx": idx,
                "t_start_sec": idx * bin_sec,
                "t_end_sec": (idx + 1) * bin_sec,
                "task_goodput_tps": task_counts[idx] / bin_sec,
                "req_throughput_tps": req_counts[idx] / bin_sec,
                "req_throughput_by_agent_tps": {
                    aid: req_counts_by_agent[aid][idx] / bin_sec for aid in AGENT_IDS
                },
                "cumulative_tasks_completed": cum_tasks,
                "cumulative_reqs_completed": cum_reqs,
            }
        )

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


def _estimate_memory_story(
    *,
    system_prompt_lens: Dict[str, int],
    query_tokens: int,
    max_new_tokens_by_agent: Dict[str, int],
    kv_budget_tokens: int,
) -> Dict[str, Any]:
    static_prefix_total = sum(int(system_prompt_lens.get(aid, 0) or 0) for aid in AGENT_IDS)
    a_new = int(max_new_tokens_by_agent.get("agentA", 0) or 0)
    b_new = int(max_new_tokens_by_agent.get("agentB", 0) or 0)
    c_new = int(max_new_tokens_by_agent.get("agentC", 0) or 0)
    a_prompt = int(system_prompt_lens.get("agentA", 0) or 0) + int(query_tokens)
    b_prompt = int(system_prompt_lens.get("agentB", 0) or 0) + a_new
    c_prompt = int(system_prompt_lens.get("agentC", 0) or 0) + b_new
    live_before_c = a_prompt + b_prompt + b_new + c_new
    return {
        "kv_budget_tokens": kv_budget_tokens,
        "static_prefix_total_tokens": static_prefix_total,
        "approx_agentA_prompt_tokens": a_prompt,
        "approx_agentB_prompt_tokens": b_prompt,
        "approx_agentC_prompt_tokens": c_prompt,
        "approx_live_tokens_before_agentC": live_before_c,
        "approx_budget_headroom_before_agentC": kv_budget_tokens - live_before_c,
    }


async def _run_single_task(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    task_id: str,
    user_query: str,
    system_prompts: Dict[str, str],
    system_prompt_lens: Dict[str, int],
    max_new_tokens_by_agent: Dict[str, int],
    react_turns: int = 1,
    react_tokens_per_turn: int = 150,
    react_observation_tokens: int = 50,
    timeout_sec: float,
    experiment_start_perf: float,
) -> TaskRunResult:
    """执行一个四阶段 DAG 任务：A → (B, C) → D

    Diamond topology:
      - Stage 0: Agent A processes user query
      - Stage 1: Agent B and C run in parallel (both depend on A's output)
      - Stage 2: Agent D waits for BOTH B and C, then synthesizes final result
    """
    arrival_perf = time.perf_counter()
    arrival_offset = arrival_perf - experiment_start_perf
    task_arrival_time = time.time()  # Wall-clock timestamp, matches scheduler's time.time()
    req_rows: List[RequestRunResult] = []

    # Task-level attained service for the LAS scheduling policy: cumulative
    # completion tokens this task has generated across all prior stages/turns.
    task_attained_tokens = 0

    # DAG metadata for scheduler
    TOTAL_STAGES = len(AGENT_IDS)

    # Stage 0: Agent A (root)
    agent_a_output, agent_a_tokens = await _run_agent_stage(
        session, base_url,
        task_id=task_id,
        agent_id="agentA",
        stage_idx=0,
        input_text=user_query,
        system_prompts=system_prompts,
        system_prompt_lens=system_prompt_lens,
        max_new_tokens_by_agent=max_new_tokens_by_agent,
        react_turns=react_turns,
        react_tokens_per_turn=react_tokens_per_turn,
        react_observation_tokens=react_observation_tokens,
        timeout_sec=timeout_sec,
        experiment_start_perf=experiment_start_perf,
        task_arrival_time=task_arrival_time,
        total_stages=TOTAL_STAGES,
        successors_by_node=DAG_EDGES,
        prefix_by_node=PREFIX_BY_NODE,
        task_attained_tokens=task_attained_tokens,
        req_rows=req_rows,
    )
    task_attained_tokens += agent_a_tokens

    # Stage 1: Agent B and C in parallel (both take A's output)
    task_b = asyncio.create_task(_run_agent_stage(
        session, base_url,
        task_id=task_id,
        agent_id="agentB",
        stage_idx=1,
        input_text=agent_a_output,
        system_prompts=system_prompts,
        system_prompt_lens=system_prompt_lens,
        max_new_tokens_by_agent=max_new_tokens_by_agent,
        react_turns=react_turns,
        react_tokens_per_turn=react_tokens_per_turn,
        react_observation_tokens=react_observation_tokens,
        timeout_sec=timeout_sec,
        experiment_start_perf=experiment_start_perf,
        task_arrival_time=task_arrival_time,
        total_stages=TOTAL_STAGES,
        successors_by_node=DAG_EDGES,
        prefix_by_node=PREFIX_BY_NODE,
        task_attained_tokens=task_attained_tokens,
        req_rows=req_rows,
    ))

    task_c = asyncio.create_task(_run_agent_stage(
        session, base_url,
        task_id=task_id,
        agent_id="agentC",
        stage_idx=1,
        input_text=agent_a_output,
        system_prompts=system_prompts,
        system_prompt_lens=system_prompt_lens,
        max_new_tokens_by_agent=max_new_tokens_by_agent,
        react_turns=react_turns,
        react_tokens_per_turn=react_tokens_per_turn,
        react_observation_tokens=react_observation_tokens,
        timeout_sec=timeout_sec,
        experiment_start_perf=experiment_start_perf,
        task_arrival_time=task_arrival_time,
        total_stages=TOTAL_STAGES,
        successors_by_node=DAG_EDGES,
        prefix_by_node=PREFIX_BY_NODE,
        task_attained_tokens=task_attained_tokens,
        req_rows=req_rows,
    ))

    # Wait for both B and C to complete
    results_b, results_c = await asyncio.gather(task_b, task_c)
    agent_b_output, agent_b_tokens = results_b
    agent_c_output, agent_c_tokens = results_c
    task_attained_tokens += agent_b_tokens + agent_c_tokens

    # Stage 2: Agent D (join point - depends on both B and C)
    combined_input = f"[Output from agentB]: {agent_b_output}\n\n[Output from agentC]: {agent_c_output}"
    agent_d_output, agent_d_tokens = await _run_agent_stage(
        session, base_url,
        task_id=task_id,
        agent_id="agentD",
        stage_idx=2,
        input_text=combined_input,
        system_prompts=system_prompts,
        system_prompt_lens=system_prompt_lens,
        max_new_tokens_by_agent=max_new_tokens_by_agent,
        react_turns=react_turns,
        react_tokens_per_turn=react_tokens_per_turn,
        react_observation_tokens=react_observation_tokens,
        timeout_sec=timeout_sec,
        experiment_start_perf=experiment_start_perf,
        task_arrival_time=task_arrival_time,
        total_stages=TOTAL_STAGES,
        successors_by_node=DAG_EDGES,
        prefix_by_node=PREFIX_BY_NODE,
        task_attained_tokens=task_attained_tokens,
        req_rows=req_rows,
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


async def _run_agent_stage(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    task_id: str,
    agent_id: str,
    stage_idx: int,
    input_text: str,
    system_prompts: Dict[str, str],
    system_prompt_lens: Dict[str, int],
    max_new_tokens_by_agent: Dict[str, int],
    react_turns: int,
    react_tokens_per_turn: int,
    react_observation_tokens: int,
    timeout_sec: float,
    experiment_start_perf: float,
    task_arrival_time: float,
    total_stages: int,
    successors_by_node: Dict[str, List[str]],
    prefix_by_node: Dict[str, str],
    task_attained_tokens: int,
    req_rows: List[RequestRunResult],
) -> Tuple[str, int]:
    """Run a single agent stage with optional ReAct turns.

    Returns:
        (final_output_text, total_completion_tokens_generated_in_this_stage)
    """
    agent_context = input_text
    stage_final_tokens = int(max_new_tokens_by_agent.get(agent_id, 0) or 0)
    sys_prompt_len = int(system_prompt_lens.get(agent_id, 0) or 0)
    stage_tokens_generated = 0
    stage_elapsed_service_sec = 0.0
    successor_bindings = workflow_successors(
        agent_id,
        successors_by_node,
        prefix_by_node,
    )

    for turn in range(react_turns):
        is_final_turn = (turn == react_turns - 1)
        prompt = _build_full_prompt(system_prompts[agent_id], agent_context)
        turn_max_tokens = stage_final_tokens if is_final_turn else react_tokens_per_turn

        custom_params = {
            "task_id": task_id,
            "dag_step": stage_idx,
            "total_stages": total_stages,
            "task_arrival_time": task_arrival_time,
            "stage_elapsed": stage_elapsed_service_sec,
            "next_agent": legacy_next_agent(successor_bindings),
            "workflow_node_id": agent_id,
            "workflow_successors": successor_bindings,
            "turn_idx": turn,
            # Attained service so far (tokens from earlier stages/turns of THIS
            # task), for the LAS scheduler. The current request has not been
            # served yet, so its own tokens are excluded by construction.
            "task_attained_tokens": task_attained_tokens,
        }

        admitted_at = time.perf_counter()
        res = await _generate_once(
            session,
            base_url,
            extra_key=agent_id,
            text=prompt,
            max_new_tokens=turn_max_tokens,
            timeout_sec=timeout_sec,
            custom_params=custom_params,
        )
        finished_at = time.perf_counter()
        sys_prompt_hit_tokens = min(int(res["cached_tokens"]), sys_prompt_len)

        req_rows.append(
            RequestRunResult(
                task_id=task_id,
                agent_id=agent_id,
                turn_idx=turn,
                task_arrival_offset_sec=0.0,  # Will be set by parent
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
        )

        # Accumulate tokens generated in this turn
        stage_tokens_generated += int(res["completion_tokens"])
        stage_elapsed_service_sec += max(
            0.0,
            float(res["wall_time_sec"]) - float(res["queue_time_sec"]),
        )
        # Update task_attained_tokens for next turn (within same stage)
        task_attained_tokens += int(res["completion_tokens"])

        if is_final_turn:
            return str(res["text"]), stage_tokens_generated
        else:
            observation = _build_observation_text(react_observation_tokens)
            agent_context = (
                agent_context
                + "\n" + str(res["text"])
                + "\nObservation: " + observation + "\n"
            )

    return "", stage_tokens_generated  # Should never reach here if react_turns >= 1


def _flatten_requests(task_results: Sequence[TaskRunResult]) -> List[RequestRunResult]:
    out: List[RequestRunResult] = []
    for task in task_results:
        out.extend(task.requests)
    return out


def _plot_jct_vs_qps(
    out_path: Path,
    *,
    result: Dict[str, Any],
) -> Optional[str]:
    try:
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
    ax.set_title("JCT vs QPS")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return None


async def run_qps_experiment(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    qps: float,
    max_tasks: int,
    system_prompts: Dict[str, str],
    system_prompt_lens: Dict[str, int],
    query_chars: int,
    query_tokens: int,
    max_new_tokens_by_agent: Dict[str, int],
    react_turns: int = 1,
    react_tokens_per_turn: int = 150,
    react_observation_tokens: int = 50,
    timeout_sec: float,
    metrics_poll_sec: float,
    bin_sec: float,
) -> Dict[str, Any]:
    await _flush_cache(session, base_url, timeout_sec=min(30.0, timeout_sec if timeout_sec > 0 else 30.0))
    await _reset_evict_stats(session, base_url, system_prompts, timeout_sec=max(30.0, timeout_sec))
    # SKIP WARMUP FOR TESTING
    # await _warmup_prompts(session, base_url, system_prompts, AGENT_IDS, timeout_sec=max(30.0, timeout_sec))

    stop_event: Optional[asyncio.Event] = None
    sampler_task: Optional[asyncio.Task[Dict[str, Any]]] = None
    if metrics_poll_sec > 0:
        stop_event = asyncio.Event()
        sampler_task = asyncio.create_task(
            _sample_metrics(
                session,
                base_url,
                stop_event=stop_event,
                poll_interval_sec=metrics_poll_sec,
                timeout_sec=min(10.0, timeout_sec) if timeout_sec > 0 else 10.0,
            )
        )

    experiment_start_perf = time.perf_counter()
    inter_arrival = 1.0 / qps if qps > 0 else 0.0
    task_futures: List[asyncio.Task[TaskRunResult]] = []
    for idx in range(max_tasks):
        if idx > 0 and inter_arrival > 0:
            await asyncio.sleep(inter_arrival)
        task_id = f"task_{idx:05d}"
        query = _build_query_text(query_chars, task_id)
        task_futures.append(
            asyncio.create_task(
                _run_single_task(
                    session,
                    base_url,
                    task_id=task_id,
                    user_query=query,
                    system_prompts=system_prompts,
                    system_prompt_lens=system_prompt_lens,
                    max_new_tokens_by_agent=max_new_tokens_by_agent,
                    react_turns=react_turns,
                    react_tokens_per_turn=react_tokens_per_turn,
                    react_observation_tokens=react_observation_tokens,
                    timeout_sec=timeout_sec,
                    experiment_start_perf=experiment_start_perf,
                )
            )
        )

    task_results = await asyncio.gather(*task_futures)
    wall_sec = time.perf_counter() - experiment_start_perf
    if stop_event is not None:
        stop_event.set()
    sampler_result = (
        await sampler_task
        if sampler_task is not None
        else {"samples": [], "errors": ["metrics polling disabled"]}
    )

    request_results = _flatten_requests(task_results)
    task_summary = _summarize_tasks(task_results, wall_sec)
    request_summary = _summarize_requests(
        request_results, system_prompt_lens=system_prompt_lens, wall_sec=wall_sec
    )
    time_series = _aggregate_time_series(
        task_results, request_results, bin_sec=bin_sec, wall_sec=wall_sec
    )
    evict_stats = await _fetch_evict_stats(session, base_url, timeout_sec=10.0)
    prefix_retention = await _fetch_prefix_retention(
        session, base_url, system_prompts, timeout_sec=10.0
    )

    return {
        "qps": qps,
        "max_tasks": max_tasks,
        "query_chars": query_chars,
        "query_tokens": query_tokens,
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
        "prefix_retention": prefix_retention,
        "per_task": [asdict(r) for r in task_results],
        "per_request": [asdict(r) for r in request_results],
    }


async def run_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    timeout = _make_timeout(args.timeout_sec)
    max_new_tokens_by_agent = {
        "agentA": int(args.max_new_tokens),
        "agentB": int(args.max_new_tokens_agent_b),
        "agentC": int(args.max_new_tokens_agent_c),
        "agentD": int(args.max_new_tokens_agent_d),
    }
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Fetch actual kv_budget from SGLang server if not explicitly provided
        if args.kv_budget_tokens == KV_BUDGET_TOKENS:  # Using default value
            print("[config] fetching max_total_tokens from SGLang server...")
            try:
                async with session.get(f"{args.base_url}/get_server_info") as resp:
                    if resp.status == 200:
                        server_info = await resp.json()
                        server_max_tokens = server_info.get("max_total_tokens")
                        if server_max_tokens:
                            args.kv_budget_tokens = int(server_max_tokens)
                            print(f"[config] using server's max_total_tokens={args.kv_budget_tokens}")
                        else:
                            print(f"[config] server_info missing max_total_tokens, using default={args.kv_budget_tokens}")
                    else:
                        print(f"[config] failed to get server info (status={resp.status}), using default={args.kv_budget_tokens}")
            except Exception as e:
                print(f"[config] error fetching server info: {e}, using default={args.kv_budget_tokens}")
        else:
            print(f"[config] using explicitly provided kv_budget_tokens={args.kv_budget_tokens}")

        print("[calibration] calibrating system prompt lengths ...")
        system_prompts, system_prompt_lens, prompt_calib = await _calibrate_prompt_repeats(
            session,
            args.base_url,
            target_tokens=args.target_system_prompt_tokens,
            tolerance=args.system_prompt_tolerance,
            initial_repeats=args.initial_repeats,
            timeout_sec=args.timeout_sec,
        )
        print(f"[calibration] system prompt lengths: {system_prompt_lens}")

        print("[calibration] calibrating source query length ...")
        query_chars, query_tokens, query_calib = await _calibrate_query_chars(
            session,
            args.base_url,
            system_prompts=system_prompts,
            system_prompt_lens=system_prompt_lens,
            target_tokens=args.target_query_tokens,
            tolerance=args.query_tolerance,
            initial_chars=args.initial_query_chars,
            timeout_sec=args.timeout_sec,
        )
        print(f"[calibration] source query tokens: {query_tokens} (chars={query_chars})")

        memory_story = _estimate_memory_story(
            system_prompt_lens=system_prompt_lens,
            query_tokens=query_tokens,
            max_new_tokens_by_agent=max_new_tokens_by_agent,
            kv_budget_tokens=args.kv_budget_tokens,
        )

        all_results: Dict[str, Any] = {
            "experiment_meta": {
                "base_url": args.base_url,
                "kv_budget_tokens": args.kv_budget_tokens,
                "qps_list": _parse_float_list(args.qps_list),
                "max_tasks": args.max_tasks,
                "max_new_tokens_by_agent": max_new_tokens_by_agent,
                "react_turns": args.react_turns,
                "react_tokens_per_turn": args.react_tokens_per_turn,
                "react_observation_tokens": args.react_observation_tokens,
                "metrics_poll_sec": args.metrics_poll_ms / 1000.0,
                "time_bin_sec": args.time_bin_sec,
            },
            "calibration": {
                "system_prompt_lens": system_prompt_lens,
                "query_tokens": query_tokens,
                "query_chars": query_chars,
                "prompt_calibration": prompt_calib,
                "query_calibration": query_calib,
                "memory_story": memory_story,
            },
            "by_qps": {},
        }

        for qps in _parse_float_list(args.qps_list):
            print(f"\n[run] qps={qps:g} max_tasks={args.max_tasks}")
            summary = await run_qps_experiment(
                session,
                args.base_url,
                qps=qps,
                max_tasks=args.max_tasks,
                system_prompts=system_prompts,
                system_prompt_lens=system_prompt_lens,
                query_chars=query_chars,
                query_tokens=query_tokens,
                max_new_tokens_by_agent=max_new_tokens_by_agent,
                react_turns=args.react_turns,
                react_tokens_per_turn=args.react_tokens_per_turn,
                react_observation_tokens=args.react_observation_tokens,
                timeout_sec=args.timeout_sec,
                metrics_poll_sec=args.metrics_poll_ms / 1000.0,
                bin_sec=args.time_bin_sec,
            )
            all_results["by_qps"][str(qps)] = summary
            _checkpoint_qps_result(args, str(qps), summary)
            first_done = summary["starvation_summary"].get("first_task_completion_sec")
            zero_prefix = summary["starvation_summary"].get("zero_goodput_prefix_sec")
            req_tp = summary["request_summary"].get("throughput_reqs_per_sec")
            jct_p95 = summary["task_summary"].get("jct_seconds", {}).get("p95")
            print(
                "  first_task_completion_sec="
                f"{first_done:.3f} zero_goodput_prefix_sec={zero_prefix:.3f} "
                f"req_tp={req_tp:.3f} jct_p95={jct_p95:.3f}"
            )
            _print_per_agent_evict_reload(summary.get("evict_stats", {}))

        return all_results


def _print_per_agent_evict_reload(evict_stats: Dict[str, Any]) -> None:
    """Pretty-print per-agent sys-prompt evict & reload counts (Definition A).

    Definition A: a "reload" is counted at request admission time when the
    matched prefix is shorter than the agent's registered system-prompt length
    AND the agent has already been hit by at least one prior eviction (so a
    cold start is NOT counted as a reload).
    """
    if not isinstance(evict_stats, dict):
        return
    per_agent = evict_stats.get("per_agent")
    if not isinstance(per_agent, dict) or not per_agent:
        return
    print("  [sys-prompt per-agent evict / reload]")
    for ek in sorted(per_agent.keys()):
        st = per_agent[ek] or {}
        print(
            f"    {ek:<8} "
            f"evict_events={int(st.get('sys_prompt_evicted_events', 0)):>4d} "
            f"evict_tokens={int(st.get('sys_prompt_evicted_tokens', 0)):>7d} "
            f"reload_events={int(st.get('sys_prompt_reload_events', 0)):>4d} "
            f"reload_tokens={int(st.get('sys_prompt_reload_tokens', 0)):>7d} "
            f"sys_len={int(st.get('sys_prompt_len', 0)):>5d}"
        )


def _print_summary(result: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print("Four-Agent Diamond DAG Benchmark Summary")
    print("=" * 80)
    meta = result.get("experiment_meta", {})
    react_turns = meta.get("react_turns", 1)
    calib = result["calibration"]
    print(f"System prompt lengths    : {calib['system_prompt_lens']}")
    print(f"Source query tokens      : {calib['query_tokens']}")
    if react_turns > 1:
        print(f"ReAct mode               : {react_turns} turns/agent "
              f"({meta.get('react_tokens_per_turn', '?')} tok/turn, "
              f"{meta.get('react_observation_tokens', '?')} tok/obs)")
    ms = calib["memory_story"]
    print(
        "Approx live tokens pre-C : "
        f"{ms['approx_live_tokens_before_agentC']} / budget={ms['kv_budget_tokens']}"
    )
    print("-" * 80)
    for qps_key in sorted(result["by_qps"], key=lambda x: float(x)):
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
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Three-agent chain benchmark for reproducing LPM forward starvation.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    #记得改端口号
    parser.add_argument("--kv-budget-tokens", type=int, default=KV_BUDGET_TOKENS)
    parser.add_argument("--target-system-prompt-tokens", type=int, default=4500)
    parser.add_argument("--system-prompt-tolerance", type=int, default=120)
    parser.add_argument("--target-query-tokens", type=int, default=20)
    parser.add_argument("--query-tolerance", type=int, default=4)
    parser.add_argument("--initial-repeats", type=int, default=34)
    parser.add_argument("--initial-query-chars", type=int, default=120)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-new-tokens-agent-b", type=int, default=512)
    parser.add_argument("--max-new-tokens-agent-c", type=int, default=512)
    parser.add_argument("--max-new-tokens-agent-d", type=int, default=512)
    # ---- ReAct 多轮参数 ----
    parser.add_argument(
        "--react-turns", type=int, default=1,
        help="每个 agent 步骤的 ReAct 轮次数。1=单轮（默认，兼容旧行为）。",
    )
    parser.add_argument(
        "--react-tokens-per-turn", type=int, default=150,
        help="ReAct 中间轮（非最后一轮）每次生成的 token 数。",
    )
    parser.add_argument(
        "--react-observation-tokens", type=int, default=50,
        help="ReAct 中间轮之间插入的模拟 Observation 文本长度（token 数）。",
    )
    parser.add_argument(
        "--qps-list",
        default="0.025,0.05,0.075,0.125",
        help="Comma-separated QPS sweep values.",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=50,
        help="Keep this small for quick iteration; 60 first, 120 for confirmation.",
    )
    parser.add_argument(
        "--metrics-poll-ms",
        type=float,
        default=0.0,
        help="Metrics polling interval in ms; <=0 disables /metrics polling.",
    )
    parser.add_argument("--time-bin-sec", type=float, default=1.0)
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=0.0,
        help="<= 0 disables client-side total timeout.",
    )
    parser.add_argument(
        "--result-dir",
        default=str(_ROOT / "research_testbed" / "results" / "finallow_dag4" / "topas"),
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
    if not plot_error:
        print(f"JCT-vs-QPS plot written to: {plot_path}")


if __name__ == "__main__":
    main()
