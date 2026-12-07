#!/usr/bin/env python3
"""Replay a sealed fixed-call workflow trace through compatible /generate HTTP APIs.

No retries: an ambiguous transport failure invalidates the run rather than issuing
a duplicate LLM call. Process/cache/budget setup is the launcher's responsibility.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import inspect
import json
import math
import statistics
import time
import traceback
from pathlib import Path

from common_trace import digest, file_sha256, validate_trace


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    position = (len(values)-1) * p
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo]*(hi-position) + values[hi]*(position-lo) if hi != lo else values[lo]


def stats(values):
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "p95": percentile(values,.95), "p99": percentile(values,.99),
            "max": max(values) if values else None}


def sampling_params(call, metadata):
    return {"temperature":0.0, "top_k":1, "max_new_tokens":call["max_new_tokens"],
            "min_new_tokens":call["max_new_tokens"], "ignore_eos":True, "custom_params":metadata}


def enforce_fixed_payload(payload, call):
    if (payload.get("input_ids") != call["input_ids"] or digest(payload.get("input_ids")) != call["prompt_token_sha256"]
            or payload.get("extra_key") != call["prefix_id"]):
        raise ValueError("hook changed fixed prompt ids or prefix namespace")
    if payload.get("stream") is not False:
        raise ValueError("hook changed fixed non-streaming protocol")
    params = payload.get("sampling_params",{})
    for key, expected in (("max_new_tokens",call["max_new_tokens"]),("min_new_tokens",call["max_new_tokens"]),
                          ("ignore_eos",True),("temperature",0.0),("top_k",1)):
        if params.get(key) != expected:
            raise ValueError(f"hook changed fixed sampling parameter {key}")
    if "text" in payload:
        raise ValueError("input_ids are authoritative; a hook may not add a competing text prompt")


def estimate_completed_call_service(meta, http_latency, output_tokens, seconds_per_token, mode):
    """Observed HTTP duration minus a validated server queue field, else an explicit proxy."""
    if mode not in ("server-observed","token-proxy"):
        raise ValueError("unknown stage elapsed estimator")
    queue_fields = {name:meta[name] for name in ("queue_time_sec","queue_time") if name in meta}
    record = {"requested_mode":mode,"http_response_latency_sec":http_latency,
              "queue_fields_observed":queue_fields,"fallback":False}
    proxy = output_tokens * seconds_per_token
    if mode == "token-proxy":
        return {**record,"method":"token-proxy","source":"configured fixed output-token decode proxy",
                "service_seconds":proxy,"queue_field_used":None,"queue_value_used":None}
    reasons=[]
    for name,value in queue_fields.items():
        if type(value) not in (int,float) or not math.isfinite(value):
            reasons.append(f"{name}: nonfinite or nonnumeric")
        elif value < 0:
            reasons.append(f"{name}: negative")
        elif value > http_latency:
            reasons.append(f"{name}: exceeds observed HTTP response latency")
        else:
            return {**record,"method":"http-latency-minus-server-queue",
                    "source":f"observed HTTP response latency minus meta_info.{name}",
                    "service_seconds":max(0.0,http_latency-value),
                    "queue_field_used":name,"queue_value_used":value}
    return {**record,"method":"token-proxy","source":"fallback fixed output-token decode proxy",
            "service_seconds":proxy,"queue_field_used":None,"queue_value_used":None,
            "fallback":True,"fallback_reason":"; ".join(reasons) if reasons else "queue_time_sec/queue_time fields missing"}


class HTTPTransport:
    def __init__(self, session, base_url, timeout_sec):
        self.session, self.base_url, self.timeout_sec = session, base_url.rstrip("/"), timeout_sec

    async def post(self, path, payload):
        import aiohttp
        async with self.session.post(self.base_url+path,json=payload,
                                     timeout=aiohttp.ClientTimeout(total=self.timeout_sec)) as response:
            text = await response.text()
            if response.status < 200 or response.status >= 300:
                error = RuntimeError(f"HTTP {response.status} on {path}: {text[:1000]}")
                error.http_status, error.http_body = response.status, text
                raise error
            try:
                body = json.loads(text)
            except json.JSONDecodeError as exc:
                error = RuntimeError(f"invalid JSON on {path}: {text[:1000]}")
                error.http_status, error.http_body = response.status, text
                raise error from exc
            if not isinstance(body,dict):
                raise ValueError("expected a single-request JSON object")
            if body.get("error"):
                error = RuntimeError(f"server error on {path}: {text[:1000]}")
                error.http_status, error.http_body = response.status, text
                raise error
            return body


class HookContext:
    def __init__(self, trace, base_url, run_dir, transport):
        self.trace = {key:trace[key] for key in ("schema","workload","workflow","prefixes","trace_sha256")}
        self.base_url, self.run_dir, self.transport = base_url, Path(run_dir), transport
        self.state = {}
        self.start_epoch = None

    async def post(self, path, json_payload):
        return await self.transport.post(path,json_payload)


async def invoke_hook(hook, name, *args):
    function = getattr(hook,name,None) if hook else None
    if function is None:
        return None
    answer = function(*args)
    return await answer if inspect.isawaitable(answer) else answer


def load_hook(path):
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("_comparison_metadata_hook",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def replay(trace, transport, run_dir, base_url="", hook=None, policy="unspecified",
                 decode_seconds_per_token=0.0513, run_metadata=None, stage_elapsed_estimator="server-observed"):
    validate_trace(trace)
    if stage_elapsed_estimator not in ("server-observed","token-proxy"):
        raise ValueError("invalid stage elapsed estimator")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True,exist_ok=False)
    (run_dir/"calls").mkdir()
    ctx = HookContext(trace,base_url,run_dir,transport)
    records, task_records = [], []
    journal = (run_dir/"events.jsonl").open("x",encoding="utf-8")

    def event(kind, **fields):
        row = {"event":kind,**fields}
        journal.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
        journal.flush()

    run_manifest = {
        "schema":"topas-kvflow-fixed-replay-run/1", "policy":policy,
        "trace_sha256":trace["trace_sha256"],
        "workload":trace["workload"],"performance_eligible":trace["manifest"].get("performance_eligible",True),
        "call_plan_sha256":trace["manifest"]["call_plan_sha256"],
        "arrival_sha256":trace["manifest"]["arrival_sha256"],
        "planned_tasks":len(trace["tasks"]), "planned_calls":trace["manifest"]["num_calls"],
        "base_url":base_url, "runner_sha256":file_sha256(Path(__file__)),
        "decode_seconds_per_token":decode_seconds_per_token,
        "stage_elapsed_estimator":stage_elapsed_estimator,
        "stage_elapsed_rule":"cumulative completed same-node calls only: HTTP latency minus valid nonnegative server queue_time_sec/queue_time <= HTTP latency, otherwise explicit token proxy; configured token-proxy mode also supported",
        "retry_policy":"none; any failure/length mismatch invalidates the complete run",
        "initial_state":"managed externally by launcher; this runner does not flush, warm, or change budget",
        "provided_run_metadata":run_metadata or {},
    }
    (run_dir/"run_manifest.json").write_text(json.dumps(run_manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    try:
        await invoke_hook(hook,"prepare",ctx)
        start_perf, start_epoch = time.perf_counter(), time.time()
        ctx.start_epoch = start_epoch
        event("run_start",start_epoch=start_epoch,trace_sha256=trace["trace_sha256"])
        workflow = trace["workflow"]
        async def sleep_until(offset):
            await asyncio.sleep(max(0.0,start_perf+offset-time.perf_counter()))

        async def run_task(task):
            await sleep_until(task["arrival_offset_sec"])
            released = time.perf_counter()-start_perf
            event("task_release",task_id=task["task_id"],planned_offset=task["arrival_offset_sec"],actual_offset=released)
            task_view = {key:task[key] for key in ("task_id","user_query","arrival_offset_sec")}
            await invoke_hook(hook,"task_arrived",ctx,task_view)
            task_results = {}
            futures = {call["call_id"]:asyncio.get_running_loop().create_future() for call in task["calls"]}
            async def run_call(call):
                ready = submitted_at = finished = None
                payload, raw = None, None
                row = {"task_id":task["task_id"],"call_id":call["call_id"],"node_id":call["node_id"],
                       "prefix_id":call["prefix_id"],"depends_on":call["depends_on"],
                       "planned_prompt_tokens":call["prompt_tokens"],"planned_completion_tokens":call["max_new_tokens"],
                       "prompt_token_sha256":call["prompt_token_sha256"],"tool_delay_sec":call["tool_delay_sec"],
                       "submitted":False,"success":False}
                try:
                    for dep in call["depends_on"]:
                        await futures[dep]
                    dependencies_ready = time.perf_counter()-start_perf
                    await asyncio.sleep(call["tool_delay_sec"])
                    ready = time.perf_counter()-start_perf
                    completed = list(task_results.values())
                    same_node_service = sum(r["llm_service_seconds"] for r in completed if r["node_id"]==call["node_id"])
                    successors = [{"node_id":n,"extra_key":workflow["prefix_by_node"][n]}
                                  for n in workflow["successors"].get(call["node_id"],[])]
                    metadata = {
                        "task_id":task["task_id"], "dag_step":workflow["depth"][call["node_id"]],
                        "total_stages":len(workflow["nodes"]),
                        "task_arrival_time":start_epoch+task["arrival_offset_sec"],
                        "workflow_node_id":call["node_id"], "workflow_successors":successors,
                        "next_agent":",".join(b["node_id"] for b in successors) if successors else None,
                        "turn_idx":call["turn_idx"],
                        "stage_elapsed":same_node_service,
                        "task_attained_tokens":sum(r["completion_tokens"] for r in completed),
                        "replay_call_id":call["call_id"], "replay_trace_sha256":trace["trace_sha256"],
                    }
                    payload = {"input_ids":list(call["input_ids"]),"extra_key":call["prefix_id"],
                               "sampling_params":sampling_params(call,metadata),"stream":False}
                    update = await invoke_hook(hook,"before_call",ctx,task_view,call,payload)
                    if update is not None:
                        payload = update
                    enforce_fixed_payload(payload,call)
                    submitted_at = time.perf_counter()-start_perf
                    row["submitted"] = True
                    event("call_submitted",task_id=task["task_id"],call_id=call["call_id"],
                          node_id=call["node_id"],offset=submitted_at,
                          prompt_token_sha256=call["prompt_token_sha256"],planned_completion_tokens=call["max_new_tokens"])
                    raw = await transport.post("/generate",payload)
                    finished = time.perf_counter()-start_perf
                    meta = raw.get("meta_info",{}) or {}
                    prompt_n, output_n = meta.get("prompt_tokens"),meta.get("completion_tokens")
                    if type(prompt_n) is not int or type(output_n) is not int:
                        raise ValueError("server omitted integer prompt_tokens/completion_tokens; cannot verify fixed calls")
                    row.update({"prompt_tokens":prompt_n,"completion_tokens":output_n,
                                "cached_tokens":meta.get("cached_tokens"),
                                "actual_input_hash_match":digest(payload["input_ids"])==call["prompt_token_sha256"],
                                "prompt_length_match":prompt_n==call["prompt_tokens"],
                                "completion_length_match":output_n==call["max_new_tokens"]})
                    if not row["prompt_length_match"] or not row["completion_length_match"]:
                        raise ValueError("server token lengths differ from the sealed call plan")
                    service_record = estimate_completed_call_service(meta,finished-submitted_at,output_n,
                                                                     decode_seconds_per_token,stage_elapsed_estimator)
                    row["llm_service_estimator"] = service_record
                    row["llm_service_seconds"] = service_record["service_seconds"]
                    call_index = next(i for i,c in enumerate(task["calls"]) if c["call_id"] == call["call_id"])
                    stage_finished = not any(c["node_id"]==call["node_id"] for c in task["calls"][call_index+1:])
                    observed_call = {**call,"client_observation":{"stage_finished":stage_finished,
                                     "task_finished":len(task_results)+1==len(task["calls"]),
                                     "observed_completion_tokens":output_n}}
                    await invoke_hook(hook,"after_call",ctx,task_view,observed_call,raw)
                    row["success"] = True
                    task_results[call["call_id"]] = row
                except BaseException as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    if hasattr(exc,"http_status"):
                        row["http_status"],row["http_body"] = exc.http_status,exc.http_body
                    row["traceback"] = traceback.format_exc()
                finally:
                    row.update({"ready_offset_sec":ready,"submitted_offset_sec":submitted_at,
                                "response_finish_offset_sec":finished,
                                "client_response_latency_sec":(finished-submitted_at if finished is not None and submitted_at is not None else None)})
                    if raw is not None:
                        row["raw_response"] = raw
                    if payload is not None:
                        row["submitted_payload"] = payload
                    filename = digest(call["call_id"])+".json"
                    (run_dir/"calls"/filename).write_text(json.dumps(row,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
                    record = {k:v for k,v in row.items() if k not in ("raw_response","submitted_payload","traceback")}
                    records.append(record)
                    event("call_finished",**record)
                    if row["success"]:
                        futures[call["call_id"]].set_result(row)
                    else:
                        futures[call["call_id"]].set_exception(RuntimeError(row.get("error","call failed")))
                        # Root calls without descendants must not leave unobserved exceptions.
                        futures[call["call_id"]].exception()
                return row
            rows = await asyncio.gather(*(run_call(c) for c in task["calls"]))
            ok = all(r["success"] for r in rows)
            finish = max((r["response_finish_offset_sec"] for r in rows if r["response_finish_offset_sec"] is not None),default=None)
            task_record = {"task_id":task["task_id"],"planned_arrival_offset_sec":task["arrival_offset_sec"],
                           "actual_release_offset_sec":released,"release_lag_sec":released-task["arrival_offset_sec"],
                           "finish_offset_sec":finish,"success":ok,"planned_calls":len(task["calls"]),
                           "submitted_calls":sum(r["submitted"] for r in rows),
                           "verified_calls":sum(r["success"] for r in rows),
                           "jct_seconds":finish-task["arrival_offset_sec"] if ok else None,
                           "jct_from_actual_release_seconds":finish-released if ok else None}
            task_records.append(task_record)
            event("task_finished",**task_record)
        await asyncio.gather(*(run_task(task) for task in trace["tasks"]))
        makespan = time.perf_counter()-start_perf
        await invoke_hook(hook,"finish",ctx)
        completed = [t["jct_seconds"] for t in task_records if t["success"]]
        verified = [r for r in records if r["success"]]
        valid = len(verified)==trace["manifest"]["num_calls"] and len(completed)==len(trace["tasks"])
        summary = {
            "schema":"topas-kvflow-fixed-replay-summary/1","valid_for_policy_comparison":valid,
            "policy":policy,"trace_sha256":trace["trace_sha256"],
            "workload":trace["workload"],"performance_eligible":trace["manifest"].get("performance_eligible",True),
            "arrival_sha256":trace["manifest"]["arrival_sha256"],
            "call_plan_sha256":trace["manifest"]["call_plan_sha256"],
            "num_planned_tasks":len(trace["tasks"]),"num_completed_tasks":len(completed),
            "num_planned_calls":trace["manifest"]["num_calls"],
            "num_submitted_calls":sum(r["submitted"] for r in records),"num_verified_calls":len(verified),
            "num_failed_or_skipped_calls":sum(not r["success"] for r in records),
            "makespan_from_run_start_sec":makespan,
            "request_throughput_calls_per_sec":len(verified)/makespan if makespan>0 else None,
            "task_jct_seconds":stats(completed),"client_response_latency_seconds":stats([r["client_response_latency_sec"] for r in verified]),
            "release_lag_seconds":stats([t["release_lag_sec"] for t in task_records]),
            "stage_elapsed_estimator":stage_elapsed_estimator,
            "stage_service_fallback_count":sum(r.get("llm_service_estimator",{}).get("fallback",False) for r in records),
            "stage_service_fallback_reasons":[{"call_id":r["call_id"],"reason":r["llm_service_estimator"]["fallback_reason"]} for r in records if r.get("llm_service_estimator",{}).get("fallback")],
            "total_verified_prompt_tokens":sum(r["prompt_tokens"] for r in verified),
            "total_verified_completion_tokens":sum(r["completion_tokens"] for r in verified),
            "per_task":sorted(task_records,key=lambda t:t["task_id"]),
            "per_call":sorted(records,key=lambda r:r["call_id"]),
            "notes":["Task JCT uses planned offline arrival offset and client HTTP completion.",
                     "Raw server responses and exact submitted payloads are preserved under calls/.",
                     "No generated response text is read or used to build later prompts.",
                     "Any missing, skipped, failed, or length-mismatched call invalidates comparison."],
        }
        (run_dir/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
        event("run_finished",valid_for_policy_comparison=valid,makespan_sec=makespan)
        return summary
    except BaseException as exc:
        (run_dir/"run_failure.json").write_text(json.dumps({"error":repr(exc),"traceback":traceback.format_exc()},ensure_ascii=False,indent=2),encoding="utf-8")
        raise
    finally:
        journal.close()


async def _main(args):
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    import aiohttp
    metadata = json.loads(args.run_metadata.read_text()) if args.run_metadata else {}
    metadata["backend_name"] = args.backend_name
    metadata["backend_version"] = args.backend_version
    metadata["comparison_scope"] = "complete serving systems; runtime versions may differ, not an isolated same-version policy comparison"
    if args.compatibility_manifest:
        metadata["compatibility_manifest"] = json.loads(args.compatibility_manifest.read_text())
        metadata["compatibility_manifest_sha256"] = file_sha256(args.compatibility_manifest)
    if args.hook:
        metadata["hook_file_sha256"] = file_sha256(args.hook)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        transport = HTTPTransport(session,args.base_url,args.timeout_sec)
        summary = await replay(trace,transport,args.output_dir,args.base_url,load_hook(args.hook),
                               args.policy,args.decode_seconds_per_token,metadata,
                               stage_elapsed_estimator=args.stage_elapsed_estimator)
    print(json.dumps({k:summary[k] for k in ("valid_for_policy_comparison","policy","num_planned_calls","num_verified_calls","task_jct_seconds")},ensure_ascii=False))
    return 0 if summary["valid_for_policy_comparison"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace",type=Path,required=True)
    parser.add_argument("--base-url",default="http://127.0.0.1:31180")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--policy",default="unspecified")
    parser.add_argument("--backend-name")
    parser.add_argument("--backend-version")
    parser.add_argument("--compatibility-manifest",type=Path)
    parser.add_argument("--hook",type=Path)
    parser.add_argument("--run-metadata",type=Path)
    parser.add_argument("--timeout-sec",type=float,default=3600)
    parser.add_argument("--decode-seconds-per-token",type=float,default=0.0513)
    parser.add_argument("--stage-elapsed-estimator",choices=["server-observed","token-proxy"],default="server-observed")
    parser.add_argument("--validate-only",action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        trace = json.loads(args.trace.read_text(encoding="utf-8"))
        print(json.dumps(validate_trace(trace), ensure_ascii=False))
        return
    if not args.validate_only and args.output_dir is None:
        parser.error("--output-dir is required for replay")
    if not args.validate_only and (not args.backend_name or not args.backend_version):
        parser.error("--backend-name and --backend-version are required to distinguish complete-system runtime versions")
    if not math.isfinite(args.decode_seconds_per_token) or args.decode_seconds_per_token < 0:
        parser.error("invalid stage service proxy")
    raise SystemExit(asyncio.run(_main(args)))


if __name__ == "__main__":
    main()
