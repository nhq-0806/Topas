#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ten-agent wide DAG benchmark for multi-agent scheduling scale tests.

This benchmark reuses the request/metric/cache-probe machinery from
``test_dag4_diamond.py`` but replaces the fixed diamond executor with a generic
layered DAG executor.  The workload is synthetic by design: each DAG node is a
distinct cache namespace / agent prefix so the scheduler faces a larger
agent-residency decision than Chain-3, DAG-4, or the 5-agent MetaGPT pipelines.

Topology summary:

    agent00
      -> agent01, agent02, agent03
      -> agent04, agent05, agent06, agent07
      -> agent08
      -> agent09

The middle layers contain fan-out and fan-in, so multiple unique agent prefixes
can be ready concurrently within each workflow instance.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    import aiohttp
except ImportError as e:  # pragma: no cover
    raise SystemExit("pip install aiohttp") from e

from research_testbed import test_dag4_diamond as diamond
from research_testbed.topas_workflow import validate_workflow


KV_BUDGET_TOKENS = diamond.KV_BUDGET_TOKENS
AGENT_IDS: Tuple[str, ...] = tuple(f"agent{i:02d}" for i in range(10))

DAG10_PREFIX_TARGET_TOKENS: Dict[str, int] = {
    "agent00": 1200,
    "agent01": 1600,
    "agent02": 2100,
    "agent03": 1800,
    "agent04": 2200,
    "agent05": 1700,
    "agent06": 1900,
    "agent07": 1500,
    "agent08": 2000,
    "agent09": 2000,
}

ROLE_NAMES: Dict[str, str] = {
    "agent00": "RequirementIntake",
    "agent01": "ProductPlanner",
    "agent02": "SecurityAnalyst",
    "agent03": "DataAnalyst",
    "agent04": "BackendDesigner",
    "agent05": "FrontendDesigner",
    "agent06": "ThreatModeler",
    "agent07": "EvaluationPlanner",
    "agent08": "ImplementationLead",
    "agent09": "IntegrationReviewer",
}

DAG_EDGES: Dict[str, List[str]] = {
    "agent00": ["agent01", "agent02", "agent03"],
    "agent01": ["agent04", "agent05"],
    "agent02": ["agent06"],
    "agent03": ["agent07"],
    "agent04": ["agent08"],
    "agent06": ["agent08"],
    "agent05": ["agent09"],
    "agent07": ["agent09"],
    "agent08": ["agent09"],
}
PREFIX_BY_NODE: Dict[str, str] = {agent_id: agent_id for agent_id in AGENT_IDS}
validate_workflow(AGENT_IDS, DAG_EDGES, PREFIX_BY_NODE)


def _install_dag10_globals() -> None:
    """Point shared diamond helpers at the DAG-10 agent set."""
    diamond.AGENT_IDS = AGENT_IDS
    diamond._ROLE_NAMES = ROLE_NAMES


async def _calibrate_prompt_repeats_by_agent(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    target_tokens_by_agent: Dict[str, int],
    tolerance: int,
    initial_repeats: int,
    timeout_sec: float,
    max_rounds: int = 6,
) -> Tuple[Dict[str, str], Dict[str, int], Dict[str, Any]]:
    """Calibrate each agent prompt to its own target prefix length."""
    _install_dag10_globals()
    repeats = {aid: initial_repeats for aid in AGENT_IDS}
    history: List[Dict[str, Any]] = []
    for _ in range(max_rounds):
        specs = diamond._build_prompt_specs(repeats)
        prompts = {key: diamond._generate_system_prompt(spec) for key, spec in specs.items()}
        lens = await diamond._probe_prefix_lengths(
            session, base_url, prompts, timeout_sec=timeout_sec
        )
        history.append({"repeats": dict(repeats), "lengths": dict(lens)})
        measured_total = sum(int(lens.get(key, 0) or 0) for key in AGENT_IDS)
        target_total = sum(target_tokens_by_agent.values())
        if (
            lens
            and abs(measured_total - target_total) <= tolerance
            and all(
            abs(int(lens.get(key, 0)) - int(target_tokens_by_agent[key])) <= tolerance
            for key in AGENT_IDS
            )
        ):
            return prompts, lens, {
                "target_tokens_by_agent": dict(target_tokens_by_agent),
                "target_total_tokens": target_total,
                "measured_total_tokens": measured_total,
                "history": history,
                "rounds": len(history),
            }
        for key in AGENT_IDS:
            measured = int(lens.get(key, 0) or 0)
            if measured <= 0:
                continue
            target = int(target_tokens_by_agent[key])
            ratio = target / float(measured)
            estimated = max(1, int(round(repeats[key] * ratio)))
            if estimated == repeats[key]:
                estimated += 1 if measured < target else -1
                estimated = max(1, estimated)
            repeats[key] = estimated

    specs = diamond._build_prompt_specs(repeats)
    prompts = {key: diamond._generate_system_prompt(spec) for key, spec in specs.items()}
    lens = await diamond._probe_prefix_lengths(session, base_url, prompts, timeout_sec=timeout_sec)
    history.append({"repeats": dict(repeats), "lengths": dict(lens)})
    return prompts, lens, {
        "target_tokens_by_agent": dict(target_tokens_by_agent),
        "target_total_tokens": sum(target_tokens_by_agent.values()),
        "measured_total_tokens": sum(int(lens.get(key, 0) or 0) for key in AGENT_IDS),
        "history": history,
        "rounds": len(history),
    }


async def _calibrate_query_chars_for_agent(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    system_prompts: Dict[str, str],
    system_prompt_lens: Dict[str, int],
    agent_id: str,
    target_tokens: int,
    tolerance: int,
    initial_chars: int,
    timeout_sec: float,
    max_rounds: int = 6,
) -> Tuple[int, int, Dict[str, Any]]:
    """Calibrate source query length using the DAG-10 source agent prompt."""
    query_chars = initial_chars
    history: List[Dict[str, Any]] = []
    for _ in range(max_rounds):
        measured = await diamond._measure_query_tokens(
            session,
            base_url,
            system_prompt=system_prompts[agent_id],
            system_prompt_len=system_prompt_lens[agent_id],
            query_chars=query_chars,
            timeout_sec=timeout_sec,
        )
        history.append({"query_chars": query_chars, "measured_query_tokens": measured})
        if abs(measured - target_tokens) <= tolerance:
            return query_chars, measured, {
                "calibration_agent_id": agent_id,
                "history": history,
                "rounds": len(history),
            }
        if measured <= 0:
            query_chars += 32
            continue
        ratio = target_tokens / float(measured)
        next_chars = max(32, int(round(query_chars * ratio)))
        if next_chars == query_chars:
            next_chars += 16 if measured < target_tokens else -16
            next_chars = max(32, next_chars)
        query_chars = next_chars

    measured = await diamond._measure_query_tokens(
        session,
        base_url,
        system_prompt=system_prompts[agent_id],
        system_prompt_len=system_prompt_lens[agent_id],
        query_chars=query_chars,
        timeout_sec=timeout_sec,
    )
    history.append({"query_chars": query_chars, "measured_query_tokens": measured})
    return query_chars, measured, {
        "calibration_agent_id": agent_id,
        "history": history,
        "rounds": len(history),
    }


def _all_nodes() -> List[str]:
    nodes = set(AGENT_IDS)
    nodes.update(DAG_EDGES.keys())
    for children in DAG_EDGES.values():
        nodes.update(children)
    return sorted(nodes)


def predecessors() -> Dict[str, List[str]]:
    preds = {node: [] for node in _all_nodes()}
    for parent, children in DAG_EDGES.items():
        for child in children:
            preds.setdefault(child, []).append(parent)
    return {node: sorted(parents) for node, parents in preds.items()}


def successors() -> Dict[str, List[str]]:
    succs = {node: [] for node in _all_nodes()}
    for parent, children in DAG_EDGES.items():
        succs[parent] = sorted(children)
    return succs


def topological_layers() -> List[List[str]]:
    """Return deterministic Kahn layers and validate the DAG."""
    return validate_workflow(AGENT_IDS, DAG_EDGES, PREFIX_BY_NODE)


def _combine_parent_outputs(node: str, outputs: Dict[str, str], user_query: str) -> str:
    parents = predecessors()[node]
    if not parents:
        return user_query
    chunks = [f"[Output from {parent}]: {outputs[parent]}" for parent in parents]
    return "\n\n".join(chunks)


def _estimate_memory_story(
    *,
    system_prompt_lens: Dict[str, int],
    query_tokens: int,
    max_new_tokens_by_agent: Dict[str, int],
    kv_budget_tokens: int,
) -> Dict[str, Any]:
    """DAG-10 analogue of DAG-4's memory-story calibration block."""
    static_prefix_total = sum(int(system_prompt_lens.get(aid, 0) or 0) for aid in AGENT_IDS)
    decode_total = sum(int(max_new_tokens_by_agent.get(aid, 0) or 0) for aid in AGENT_IDS)
    source_prompt = int(system_prompt_lens.get("agent00", 0) or 0) + int(query_tokens)
    terminal = "agent09"
    terminal_prompt = (
        int(system_prompt_lens.get(terminal, 0) or 0)
        + sum(int(max_new_tokens_by_agent.get(parent, 0) or 0) for parent in predecessors()[terminal])
    )
    return {
        "kv_budget_tokens": kv_budget_tokens,
        "static_prefix_total_tokens": static_prefix_total,
        "target_static_prefix_total_tokens": sum(DAG10_PREFIX_TARGET_TOKENS.values()),
        "approx_source_prompt_tokens": source_prompt,
        "approx_terminal_prompt_tokens": terminal_prompt,
        "approx_total_decode_tokens_per_task": decode_total,
        "approx_budget_headroom_for_static_prefixes": kv_budget_tokens - static_prefix_total,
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
    react_turns: int,
    react_tokens_per_turn: int,
    react_observation_tokens: int,
    timeout_sec: float,
    experiment_start_perf: float,
) -> diamond.TaskRunResult:
    """Execute one DAG-10 workflow instance layer by layer."""
    layers = topological_layers()
    node_to_stage = {
        node: stage_idx
        for stage_idx, layer in enumerate(layers)
        for node in layer
    }
    total_stages = len(AGENT_IDS)
    arrival_perf = time.perf_counter()
    arrival_offset = arrival_perf - experiment_start_perf
    task_arrival_time = time.time()
    req_rows: List[diamond.RequestRunResult] = []
    outputs: Dict[str, str] = {}
    task_attained_tokens = 0

    for layer in layers:
        layer_jobs = []
        for node in layer:
            layer_jobs.append(
                asyncio.create_task(
                    diamond._run_agent_stage(
                        session,
                        base_url,
                        task_id=task_id,
                        agent_id=node,
                        stage_idx=node_to_stage[node],
                        input_text=_combine_parent_outputs(node, outputs, user_query),
                        system_prompts=system_prompts,
                        system_prompt_lens=system_prompt_lens,
                        max_new_tokens_by_agent=max_new_tokens_by_agent,
                        react_turns=react_turns,
                        react_tokens_per_turn=react_tokens_per_turn,
                        react_observation_tokens=react_observation_tokens,
                        timeout_sec=timeout_sec,
                        experiment_start_perf=experiment_start_perf,
                        task_arrival_time=task_arrival_time,
                        total_stages=total_stages,
                        successors_by_node=DAG_EDGES,
                        prefix_by_node=PREFIX_BY_NODE,
                        task_attained_tokens=task_attained_tokens,
                        req_rows=req_rows,
                    )
                )
            )

        layer_results = await asyncio.gather(*layer_jobs)
        for node, (output_text, generated_tokens) in zip(layer, layer_results):
            outputs[node] = output_text
            task_attained_tokens += generated_tokens

    finish_offset = max((r.finish_offset_sec for r in req_rows), default=arrival_offset)
    return diamond.TaskRunResult(
        task_id=task_id,
        arrival_offset_sec=arrival_offset,
        finish_offset_sec=finish_offset,
        jct_seconds=finish_offset - arrival_offset,
        total_prompt_tokens=sum(r.prompt_tokens for r in req_rows),
        total_cached_tokens=sum(r.cached_tokens for r in req_rows),
        total_actual_prefill_tokens=sum(r.actual_prefill_tokens for r in req_rows),
        total_decode_tokens=sum(r.completion_tokens for r in req_rows),
        total_queue_time_sec=sum(r.queue_time_sec for r in req_rows),
        request_count=len(req_rows),
        requests=req_rows,
    )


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
    react_turns: int,
    react_tokens_per_turn: int,
    react_observation_tokens: int,
    timeout_sec: float,
    metrics_poll_sec: float,
    bin_sec: float,
) -> Dict[str, Any]:
    _install_dag10_globals()
    await diamond._flush_cache(
        session, base_url, timeout_sec=min(30.0, timeout_sec if timeout_sec > 0 else 30.0)
    )
    await diamond._reset_evict_stats(
        session, base_url, system_prompts, timeout_sec=max(30.0, timeout_sec)
    )

    stop_event: Optional[asyncio.Event] = None
    sampler_task: Optional[asyncio.Task[Dict[str, Any]]] = None
    if metrics_poll_sec > 0:
        stop_event = asyncio.Event()
        sampler_task = asyncio.create_task(
            diamond._sample_metrics(
                session,
                base_url,
                stop_event=stop_event,
                poll_interval_sec=metrics_poll_sec,
                timeout_sec=min(10.0, timeout_sec) if timeout_sec > 0 else 10.0,
            )
        )

    experiment_start_perf = time.perf_counter()
    inter_arrival = 1.0 / qps if qps > 0 else 0.0
    task_futures: List[asyncio.Task[diamond.TaskRunResult]] = []
    for idx in range(max_tasks):
        if idx > 0 and inter_arrival > 0:
            await asyncio.sleep(inter_arrival)
        task_id = f"task_{idx:05d}"
        query = diamond._build_query_text(query_chars, task_id)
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

    request_results = diamond._flatten_requests(task_results)
    task_summary = diamond._summarize_tasks(task_results, wall_sec)
    request_summary = diamond._summarize_requests(
        request_results, system_prompt_lens=system_prompt_lens, wall_sec=wall_sec
    )
    time_series = diamond._aggregate_time_series(
        task_results, request_results, bin_sec=bin_sec, wall_sec=wall_sec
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
        "metrics_summary": diamond._summarize_metric_samples(sampler_result["samples"]),
        "metrics_samples": sampler_result["samples"],
        "metrics_errors": sampler_result["errors"],
        "evict_stats": await diamond._fetch_evict_stats(session, base_url, timeout_sec=10.0),
        "prefix_retention": await diamond._fetch_prefix_retention(
            session, base_url, system_prompts, timeout_sec=10.0
        ),
        "per_task": [asdict(r) for r in task_results],
        "per_request": [asdict(r) for r in request_results],
    }


async def run_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    _install_dag10_globals()
    timeout = diamond._make_timeout(args.timeout_sec)
    max_new_tokens_by_agent = {
        aid: int(args.max_new_tokens) for aid in AGENT_IDS
    }
    async with aiohttp.ClientSession(timeout=timeout) as session:
        if args.kv_budget_tokens == KV_BUDGET_TOKENS:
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

        print("[calibration] calibrating DAG-10 per-agent system prompt lengths ...")
        system_prompts, system_prompt_lens, prompt_calib = await _calibrate_prompt_repeats_by_agent(
            session,
            args.base_url,
            target_tokens_by_agent=DAG10_PREFIX_TARGET_TOKENS,
            tolerance=args.system_prompt_tolerance,
            initial_repeats=args.initial_repeats,
            timeout_sec=args.timeout_sec,
        )
        print(f"[calibration] system prompt lengths: {system_prompt_lens}")
        print(f"[calibration] system prompt total: {sum(system_prompt_lens.values())}")

        print("[calibration] calibrating source query length ...")
        query_chars, query_tokens, query_calib = await _calibrate_query_chars_for_agent(
            session,
            args.base_url,
            system_prompts=system_prompts,
            system_prompt_lens=system_prompt_lens,
            agent_id="agent00",
            target_tokens=args.target_query_tokens,
            tolerance=args.query_tolerance,
            initial_chars=args.initial_query_chars,
            timeout_sec=args.timeout_sec,
        )
        print(f"[calibration] query_chars={query_chars}, query_tokens={query_tokens}")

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
                "qps_list": diamond._parse_float_list(args.qps_list),
                "max_tasks": args.max_tasks,
                "max_new_tokens_by_agent": max_new_tokens_by_agent,
                "react_turns": args.react_turns,
                "react_tokens_per_turn": args.react_tokens_per_turn,
                "react_observation_tokens": args.react_observation_tokens,
                "metrics_poll_sec": args.metrics_poll_ms / 1000.0,
                "time_bin_sec": args.time_bin_sec,
                "dag_agent_count": len(AGENT_IDS),
                "dag_layers": topological_layers(),
                "dag_edges": DAG_EDGES,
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

        for qps in diamond._parse_float_list(args.qps_list):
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
            diamond._checkpoint_qps_result(args, str(qps), summary)
            first_done = summary["starvation_summary"].get("first_task_completion_sec")
            zero_prefix = summary["starvation_summary"].get("zero_goodput_prefix_sec")
            req_tp = summary["request_summary"].get("throughput_reqs_per_sec")
            jct_p95 = summary["task_summary"].get("jct_seconds", {}).get("p95")
            print(
                "  first_task_completion_sec="
                f"{first_done:.3f} zero_goodput_prefix_sec={zero_prefix:.3f} "
                f"req_tp={req_tp:.3f} jct_p95={jct_p95:.3f}"
            )
            diamond._print_per_agent_evict_reload(summary.get("evict_stats", {}))

        return all_results


def _print_summary(result: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print("Ten-Agent Wide DAG Benchmark Summary")
    print("=" * 80)
    meta = result.get("experiment_meta", {})
    calib = result["calibration"]
    print(f"System prompt lengths    : {calib['system_prompt_lens']}")
    print(f"System prompt total      : {sum(calib['system_prompt_lens'].values())}")
    print(f"Source query tokens      : {calib['query_tokens']}")
    print(f"DAG layers               : {meta.get('dag_layers')}")
    ms = calib["memory_story"]
    print(
        "Static prefixes          : "
        f"{ms['static_prefix_total_tokens']} / budget={ms['kv_budget_tokens']}"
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
        diamond._print_per_agent_evict_reload(row.get("evict_stats", {}))
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ten-agent wide DAG benchmark for TOPAS scale evaluation.",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--kv-budget-tokens", type=int, default=KV_BUDGET_TOKENS)
    parser.add_argument("--qps-list", default="0.1,0.15,0.2,0.25,0.3,0.35")
    parser.add_argument("--max-tasks", type=int, default=50)
    parser.add_argument("--result-dir", default="research_testbed/results/final_dag10/lpm_2")
    parser.add_argument("--timeout-sec", type=float, default=0.0)
    parser.add_argument("--system-prompt-tolerance", type=int, default=120)
    parser.add_argument("--initial-repeats", type=int, default=34)
    parser.add_argument("--target-query-tokens", type=int, default=20)
    parser.add_argument("--query-tolerance", type=int, default=4)
    parser.add_argument("--initial-query-chars", type=int, default=120)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--react-turns", type=int, default=1)
    parser.add_argument("--react-tokens-per-turn", type=int, default=150)
    parser.add_argument("--react-observation-tokens", type=int, default=50)
    parser.add_argument("--metrics-poll-ms", type=float, default=0.0)
    parser.add_argument("--time-bin-sec", type=float, default=1.0)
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
    plot_error = diamond._plot_jct_vs_qps(plot_path, result=result)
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
