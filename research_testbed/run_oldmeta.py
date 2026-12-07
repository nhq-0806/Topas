#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Legacy MetaGPT SOP experiment runner.

This reuses ``run_experiment.py`` for request generation, SGLang custom
params, metrics, cache probes, and result writing.  The legacy/static SOP
chain is:

    Alice -> Bob -> Eve -> Alex -> Edward

Two execution modes:

1. Trace-driven replay (default): replays a frozen trace collected by
   ``collect_traces_oldsop.py``.  For every recorded LLM call we issue one
   synthetic /generate request whose prompt/decode token counts match the
   recorded ``input_tokens_approx`` / ``output_tokens_approx``.  The role's
   system prompt is used as the shared cacheable prefix; the per-call body is
   filler sized to ``input_tokens - sys_prompt_len``.  This makes the workload
   identical across schedulers (ours vs baselines) because every policy reads
   the same frozen trace.

2. Synthetic mode: pass ``--trace-file ""`` to disable trace replay and run
   each role with the configured max_react_turns (kept for backward
   compatibility).

Usage::

    # trace-driven replay using default trace/qps/result-dir
    python research_testbed/run_oldmeta.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from research_testbed import run_experiment as base
from research_testbed.topas_workflow import (
    legacy_next_agent,
    linear_successors,
    validate_workflow,
    workflow_successors,
)


def _checkpoint_qps_result(result_dir: Path, qps_key: str, summary: Dict[str, Any]) -> None:
    """Write single QPS result immediately after completion."""
    result_dir.mkdir(parents=True, exist_ok=True)
    out_json = result_dir / f"summary_qps_{qps_key}.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  → checkpoint written to: {out_json}")


_PROMPTS_DIR = Path(__file__).resolve().parent / "metagpt_legacy_sop_prompts"
_DEFAULT_DATASET = Path(__file__).resolve().parent / "metagpt_softwaredev.json"

# DAG node -> (extra_key, prompt_filename, max_new_tokens, max_react_turns)
# Legacy MetaGPT SOP is a static role/action sequence, not TeamLeader routing.
_NODE_SPEC: Dict[str, Tuple[str, str, int, int]] = {
    "Alice": ("ProductManager", "ProductManager_Alice.txt", 4096, 3),
    "Bob": ("Architect", "Architect_Bob.txt", 4096, 3),
    "Eve": ("ProjectManager", "ProjectManager_Eve.txt", 4096, 3),
    "Alex": ("Engineer", "Engineer_Alex.txt", 4096, 3),
    "Edward": ("QaEngineer", "QaEngineer_Edward.txt", 4096, 3),
}

# Canonical execution step for each role (used as dag_step in custom_params).
_CANONICAL_STEP: Dict[str, int] = {name: i for i, name in enumerate(_NODE_SPEC)}

role_list = list(_NODE_SPEC.keys())
_SUCCESSORS_BY_NODE = linear_successors(role_list)
_PREFIX_BY_NODE = {role: spec[0] for role, spec in _NODE_SPEC.items()}
validate_workflow(role_list, _SUCCESSORS_BY_NODE, _PREFIX_BY_NODE)

TOTAL_STAGES = len(_NODE_SPEC)  # 5 for Alice->Bob->Eve->Alex->Edward

# Filler used to pad request bodies to a target token count (~1 token/word).
_FILLER_WORD = "data"


def _configure_oldmeta_workflow() -> None:
    """Install the legacy SOP workflow into the shared experiment runner."""
    base._PROMPTS_DIR = _PROMPTS_DIR
    base._DEFAULT_DATASET = _DEFAULT_DATASET
    base._NODE_SPEC = _NODE_SPEC
    base._prompt_cache = {}


async def run_experiment(args: argparse.Namespace):
    _configure_oldmeta_workflow()
    return await base.run_experiment(args)


# ---------------------------------------------------------------------------
# Trace-driven replay
# ---------------------------------------------------------------------------
def _make_body_of_tokens(n_tokens: int) -> str:
    """Build filler text with approximately ``n_tokens`` tokens (~1 token/word)."""
    n = max(0, int(n_tokens))
    if n == 0:
        return ""
    return " ".join([_FILLER_WORD] * n)


def _load_traces(path: Path) -> List[dict]:
    traces: List[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(json.loads(line))
    if not traces:
        raise ValueError(f"Trace file is empty: {path}")
    return traces


def _build_workflow_prompts() -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    """Return (extra_keys, system_prompts_by_role, unique_prompts).

    extra_keys:            role_name -> extra_key
    system_prompts_by_role role_name -> system prompt text
    unique_prompts:        extra_key -> system prompt text (one per prefix)
    """
    extra_keys: Dict[str, str] = {}
    system_prompts_by_role: Dict[str, str] = {}
    unique_prompts: Dict[str, str] = {}
    for role, (ek, prompt_file, _mnt, _mrt) in _NODE_SPEC.items():
        prompt_text = base._read_prompt(prompt_file)
        extra_keys[role] = ek
        system_prompts_by_role[role] = prompt_text
        if ek not in unique_prompts:
            unique_prompts[ek] = prompt_text
    return extra_keys, system_prompts_by_role, unique_prompts


def _build_task_plans(
    traces: List[dict],
    extra_keys: Dict[str, str],
    system_prompts_by_role: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Flatten each task trace into an ordered list of LLM-call specs."""
    plans: List[Dict[str, Any]] = []
    for t in traces:
        calls: List[Dict[str, Any]] = []
        roles_by_name = {r["role"]: r for r in t.get("roles", [])}
        order = t.get("dag_order") or list(roles_by_name.keys())
        for role in order:
            entry = roles_by_name.get(role)
            if entry is None:
                continue
            ek = extra_keys.get(role)
            if ek is None:
                # Role not in our workflow spec (unknown legacy role); skip.
                continue
            sys_prompt = system_prompts_by_role[role]
            dag_step = _CANONICAL_STEP.get(role, 0)
            for c in entry.get("llm_calls", []):
                calls.append({
                    "role": role,
                    "extra_key": ek,
                    "sys_prompt": sys_prompt,
                    "input_tokens": int(c.get("input_tokens_approx", 0) or 0),
                    "output_tokens": int(c.get("output_tokens_approx", 0) or 0),
                    "turn_idx": int(c.get("idx", 0) or 0),
                    "dag_step": dag_step,
                })
        if calls:
            plans.append({"task_id": str(t.get("task_id")), "calls": calls})
    if not plans:
        raise ValueError("No replayable tasks built from trace (no matching roles).")
    return plans


async def _run_single_task_trace(
    session,
    base_url: str,
    *,
    task_id: str,
    calls: List[Dict[str, Any]],
    sys_prompt_lens: Dict[str, int],
    timeout_sec: float,
    experiment_start_perf: float,
    min_body_tokens: int,
):
    """Replay one task's recorded LLM-call sequence as synthetic requests."""
    arrival_perf = time.perf_counter()
    arrival_offset = arrival_perf - experiment_start_perf
    # Wall-clock timestamp, matches scheduler's time.time() so the ours/topas
    # aging term computes a real wait (not a ~1.75e9 clock-base mismatch).
    task_arrival_time = time.time()
    req_rows = []
    task_attained_tokens = 0
    stage_elapsed_by_role: Dict[str, float] = {}

    for call in calls:
        role = call["role"]
        ek = call["extra_key"]
        sys_prompt = call["sys_prompt"]
        sys_len = int(sys_prompt_lens.get(ek, 0) or 0)
        body_tokens = max(min_body_tokens, int(call["input_tokens"]) - sys_len)
        body = _make_body_of_tokens(body_tokens)
        text = base._build_full_prompt(sys_prompt, body)
        out_tokens = max(1, int(call["output_tokens"]))
        successor_bindings = workflow_successors(
            role,
            _SUCCESSORS_BY_NODE,
            _PREFIX_BY_NODE,
        )

        custom_params: Dict[str, Any] = {
            "task_id": task_id,
            "dag_step": call["dag_step"],
            "total_stages": TOTAL_STAGES,
            "task_arrival_time": task_arrival_time,
            "stage_elapsed": stage_elapsed_by_role.get(role, 0.0),
            "next_agent": legacy_next_agent(successor_bindings),
            "workflow_node_id": role,
            "workflow_successors": successor_bindings,
            "turn_idx": call["turn_idx"],
            "role": role,
            "task_attained_tokens": task_attained_tokens,
        }

        admitted_at = time.perf_counter()
        res = await base._generate_once(
            session,
            base_url,
            extra_key=ek,
            text=text,
            max_new_tokens=out_tokens,
            timeout_sec=timeout_sec,
            custom_params=custom_params,
            request_context=(
                f"task_id={task_id} node_id={call['role']} "
                f"turn_idx={call['turn_idx']} extra_key={ek}"
            ),
        )
        finished_at = time.perf_counter()
        task_attained_tokens += int(res["completion_tokens"])
        stage_elapsed_by_role[role] = stage_elapsed_by_role.get(role, 0.0) + max(
            0.0,
            float(res["wall_time_sec"]) - float(res["queue_time_sec"]),
        )
        req_rows.append(base._make_request_result(
            task_id=task_id,
            node_id=role,
            ek=ek,
            turn_idx=call["turn_idx"],
            arrival_offset=arrival_offset,
            experiment_start_perf=experiment_start_perf,
            admitted_at=admitted_at,
            finished_at=finished_at,
            res=res,
            sys_prompt_len=sys_len,
        ))

    finish_offset = req_rows[-1].finish_offset_sec if req_rows else arrival_offset
    total_prompt = sum(r.prompt_tokens for r in req_rows)
    total_cached = sum(r.cached_tokens for r in req_rows)
    total_actual_prefill = sum(r.actual_prefill_tokens for r in req_rows)
    total_decode = sum(r.completion_tokens for r in req_rows)
    total_queue = sum(r.queue_time_sec for r in req_rows)
    return base.TaskRunResult(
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


async def run_qps_experiment_trace(
    session,
    base_url: str,
    *,
    qps: float,
    task_plans: List[Dict[str, Any]],
    unique_prompts: Dict[str, str],
    sys_prompt_lens: Dict[str, int],
    agent_nodes: List[str],
    timeout_sec: float,
    min_body_tokens: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    await base._flush_cache(
        session, base_url,
        timeout_sec=min(30.0, timeout_sec if timeout_sec > 0 else 30.0),
    )
    await base._reset_evict_stats(session, base_url, unique_prompts, timeout_sec=max(30.0, timeout_sec))
    # await base._warmup_prompts(session, base_url, unique_prompts, timeout_sec=timeout_sec)

    stop_event = asyncio.Event()
    sampler_task = asyncio.create_task(
        base._sample_metrics(
            session, base_url,
            stop_event=stop_event,
            poll_interval_sec=base._METRICS_POLL_SEC,
            timeout_sec=min(10.0, timeout_sec) if timeout_sec > 0 else 10.0,
        )
    )

    experiment_start_perf = time.perf_counter()
    mean_inter_arrival = 1.0 / qps if qps > 0 else 0.0
    arrival_rng = random.Random(seed) if seed is not None else random
    task_futures = []
    for idx, plan in enumerate(task_plans):
        if idx > 0 and mean_inter_arrival > 0:
            # Poisson arrival: exponentially distributed inter-arrival times
            interval = arrival_rng.expovariate(1.0 / mean_inter_arrival)
            await asyncio.sleep(interval)
        task_futures.append(
            asyncio.create_task(
                _run_single_task_trace(
                    session,
                    base_url,
                    task_id=plan["task_id"],
                    calls=plan["calls"],
                    sys_prompt_lens=sys_prompt_lens,
                    timeout_sec=timeout_sec,
                    experiment_start_perf=experiment_start_perf,
                    min_body_tokens=min_body_tokens,
                )
            )
        )

    task_results = await asyncio.gather(*task_futures)
    wall_sec = time.perf_counter() - experiment_start_perf
    stop_event.set()
    sampler_result = await sampler_task

    request_results = base._flatten_requests(task_results)
    unique_extra_keys = sorted(unique_prompts.keys())
    task_summary = base._summarize_tasks(task_results, wall_sec)
    request_summary = base._summarize_requests(
        request_results,
        sys_prompt_lens=sys_prompt_lens,
        unique_extra_keys=unique_extra_keys,
        wall_sec=wall_sec,
    )
    time_series = base._aggregate_time_series(
        task_results, request_results,
        agent_chain=agent_nodes, bin_sec=base._TIME_BIN_SEC, wall_sec=wall_sec,
    )
    evict_stats = await base._fetch_evict_stats(session, base_url, timeout_sec=10.0)
    topas_overhead = (
        evict_stats.get("topas_overhead", {})
        if isinstance(evict_stats, dict)
        else {}
    )
    prefix_retention = await base._fetch_prefix_retention(
        session, base_url, unique_prompts, timeout_sec=10.0,
    )

    return {
        "qps": qps,
        "num_tasks": len(task_plans),
        "makespan_seconds": wall_sec,
        "task_summary": task_summary,
        "request_summary": request_summary,
        "time_series": time_series,
        "starvation_summary": {
            "first_task_completion_sec": task_summary.get("first_task_completion_sec"),
            "zero_goodput_prefix_sec": time_series.get("zero_goodput_prefix_sec"),
            "req_throughput_tasks_prefix_window": request_summary.get("throughput_reqs_per_sec"),
            "jct_p95_sec": task_summary.get("jct_seconds", {}).get("p95"),
            "jct_p99_sec": task_summary.get("jct_seconds", {}).get("p99"),
        },
        "metrics_summary": base._summarize_metric_samples(sampler_result["samples"]),
        "metrics_samples": sampler_result["samples"],
        "metrics_errors": sampler_result["errors"],
        "evict_stats": evict_stats,
        "topas_overhead": topas_overhead,
        "prefix_retention": prefix_retention,
        "per_task": [base.asdict(r) for r in task_results],
        "per_request": [base.asdict(r) for r in request_results],
    }


async def run_experiment_trace(args: argparse.Namespace) -> Dict[str, Any]:
    _configure_oldmeta_workflow()
    timeout_sec = args.timeout_sec

    traces = _load_traces(Path(args.trace_file))
    extra_keys, system_prompts_by_role, unique_prompts = _build_workflow_prompts()
    task_plans = _build_task_plans(traces, extra_keys, system_prompts_by_role)
    agent_nodes = list(_NODE_SPEC.keys())

    total_calls = sum(len(p["calls"]) for p in task_plans)
    print(f"[trace] replay file: {args.trace_file}")
    print(f"[trace] tasks: {len(task_plans)}, total LLM calls: {total_calls}")
    print(f"[trace] unique prefixes: {sorted(unique_prompts.keys())}")
    print(f"[trace] min_body_tokens: {args.min_body_tokens}")

    async with base.aiohttp.ClientSession(timeout=base._make_timeout(timeout_sec)) as session:
        sys_prompt_lens = await base._probe_prefix_lengths(
            session, args.base_url, unique_prompts, timeout_sec=timeout_sec,
        )
        print(f"[calibration] system prompt token lengths: {sys_prompt_lens}")

        # Fail fast if the scheduler is wedged: calibration above only hits
        # /research/* (frontend), so a dead scheduler passes it and then every
        # replayed request silently hangs. One bounded /generate catches that.
        await base._probe_server_alive(
            session, args.base_url, timeout_sec=args.health_timeout_sec,
        )

        all_results: Dict[str, Any] = {
            "experiment_meta": {
                "base_url": args.base_url,
                "trace_file": args.trace_file,
                "qps_list": base._parse_float_list(args.qps_list),
                "num_tasks": len(task_plans),
                "mode": "trace_replay",
                "seed": args.seed,
                "extra_keys": extra_keys,
                "canonical_step": _CANONICAL_STEP,
                "min_body_tokens": args.min_body_tokens,
            },
            "calibration": {
                "sys_prompt_lens": sys_prompt_lens,
                "agent_chain": agent_nodes,
                "unique_extra_keys": sorted(unique_prompts.keys()),
            },
            "by_qps": {},
        }

        for qps in base._parse_float_list(args.qps_list):
            print(f"\n[run] qps={qps:g} tasks={len(task_plans)}")
            summary = await run_qps_experiment_trace(
                session,
                args.base_url,
                qps=qps,
                task_plans=task_plans,
                unique_prompts=unique_prompts,
                sys_prompt_lens=sys_prompt_lens,
                agent_nodes=agent_nodes,
                timeout_sec=timeout_sec,
                min_body_tokens=args.min_body_tokens,
                seed=args.seed,
            )
            all_results["by_qps"][str(qps)] = summary

            # Checkpoint immediately after each QPS completes
            result_dir = Path(args.result_dir).resolve()
            _checkpoint_qps_result(result_dir, str(qps), summary)

            first_done = summary["starvation_summary"].get("first_task_completion_sec")
            zero_prefix = summary["starvation_summary"].get("zero_goodput_prefix_sec")
            req_tp = summary["request_summary"].get("throughput_reqs_per_sec")
            jct_p95 = summary["task_summary"].get("jct_seconds", {}).get("p95")
            print(
                f"  first_task_completion_sec={first_done:.3f} "
                f"zero_goodput_prefix_sec={zero_prefix:.3f} "
                f"req_tp={req_tp:.3f} jct_p95={jct_p95:.3f}"
            )
            base._print_per_agent_evict_reload(summary.get("evict_stats", {}))
            base._print_topas_overhead(summary.get("topas_overhead", {}))

        return all_results


def _plot_jct_vs_qps(
    out_path: Path,
    *,
    result: Dict[str, Any],
) -> Optional[str]:
    """Plot mean/median/p95 JCT against QPS (same style as chain3 test)."""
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
    ax.set_title("JCT vs QPS (legacy MetaGPT SOP)")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return None


def main() -> None:
    _configure_oldmeta_workflow()

    parser = argparse.ArgumentParser(
        description="Multi-agent chain experiment (legacy MetaGPT SOP workflow).",
    )
   
    parser.add_argument(
        "--dataset",
        default=str(_DEFAULT_DATASET),
        help="Task dataset JSON path (synthetic mode only).",
    )
    parser.add_argument(
        "--trace-file",
        default=str(Path(__file__).resolve().parent / "traces_oldsop_50.jsonl"),
        help=(
            "Path to a frozen trace JSONL from collect_traces_oldsop.py. "
            "Defaults to traces_oldsop_50.jsonl. Pass an empty string to "
            "disable trace replay and use synthetic mode."
        ),
    )
    parser.add_argument(
        "--min-body-tokens",
        type=int,
        default=8,
        help="Minimum body token count per replayed request (default: 8).",
    )
    parser.add_argument(
        "--qps-list",
        default="0.15",
        help="Comma-separated QPS values.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260727,
        help="Seed for trace-replay Poisson arrivals (default: 20260727).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=base._DEFAULT_REQUEST_TIMEOUT_SEC,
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
            "Synthetic mode only. none = single-shot per agent; "
            "mock = ReAct loop with parsed tool calls and mock observations."
        ),
    )
    parser.add_argument(
        "--tool-delay-profile",
        default=None,
        help="Synthetic mode only. Path to tool_delay_profile.json.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:30002")
    parser.add_argument(
        "--result-dir",
        default=str(
            _ROOT / "research_testbed" / "results" / "overhead" / "oldmeta_topas"
        ),
    )
    args = parser.parse_args()

    result_dir = Path(args.result_dir).resolve()
    result_dir.mkdir(parents=True, exist_ok=True)

    if args.trace_file:
        result = asyncio.run(run_experiment_trace(args))
    else:
        result = asyncio.run(run_experiment(args))
    base._print_summary(result)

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
