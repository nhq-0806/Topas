#!/usr/bin/env python3
"""Common owned-server host-warm/GPU-empty preparation; never part of timed replay.

No launcher, GPU selection, process termination, package install or generate retry.
Every RPC/warm request and raw response is preserved. A verified receipt is written
only after exact static CPU contents and empty/quiescent GPU state are checked.
"""
from __future__ import annotations
import argparse
import asyncio
import json
import time
import traceback
from pathlib import Path

from common_trace import digest, file_sha256, validate_trace
from replay_trace import HTTPTransport

RECEIPT_SCHEMA = "fixed-workflow-cache-receipt/1"
MODE = "host-warm-gpu-empty"
IDLE_MESSAGES = (
    "preparation requires no waiting or running requests",
    "preparation requires no chunked request",
    "preparation found an unfinished request in a batch",
    "preparation requires every request slot to be free",
    "preparation requires every non-root radix lock to be released",
    "cache preparation requires an idle owned server",
    "request slots are still allocated",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return value


def unwrap_control(backend, response):
    require(isinstance(response,dict),"control response must be an object")
    if backend == "topas":
        require(response.get("success") is True,"TOPAS control failed: "+str(response.get("message",response)))
        state=response.get("state")
        require(isinstance(state,dict),"TOPAS response missing state")
        return state
    require(response.get("ok") is True,"KVFlow control failed: "+str(response))
    states=response.get("states")
    require(isinstance(states,list) and len(states)==1 and isinstance(states[0],dict),
            "this comparison requires exactly one KVFlow TP=1 state")
    controls=response.get("control")
    require(isinstance(controls,list) and len(controls)==1 and controls[0].get("ok") is True,
            "KVFlow command acknowledgement missing or failed")
    return states[0]


def validate_capacity(state, *, backend, gpu_capacity, cpu_budget, page_size, kv_bytes):
    require(state.get("effective_gpu_capacity_tokens")==gpu_capacity,"actual GPU KV capacity differs from common capacity")
    require(state.get("page_size")==page_size,"actual page size differs from common page size")
    require(state.get("cpu_budget_tokens")==cpu_budget,"actual usable CPU budget differs from common budget")
    require(state.get("kv_bytes_per_token")==kv_bytes,"actual KV bytes/token differs from common model layout")
    if backend == "kvflow":
        require(state.get("usable_host_capacity_tokens")==cpu_budget,"native usable CPU slots differ from common budget")
        require(integer(state.get("host_capacity_tokens"),"host_capacity_tokens")>=cpu_budget,
                "native physical host pool smaller than usable CPU budget")
    else:
        require(state.get("host_byte_cap")==cpu_budget*kv_bytes,"TOPAS host byte cap differs from common budget")


def validate_final_state(state, trace, *, backend, gpu_capacity, cpu_budget, page_size, kv_bytes):
    validate_capacity(state,backend=backend,gpu_capacity=gpu_capacity,cpu_budget=cpu_budget,
                      page_size=page_size,kv_bytes=kv_bytes)
    require(state.get("hostwarm_gpuempty_verified") is True,"backend did not verify host-warm/GPU-empty state")
    require(state.get("gpu_allocated_tokens")==0,"GPU allocator still owns KV tokens")
    require(state.get("pending_transfers")==0,"cache transfers remain pending")
    rows=state.get("prefixes")
    require(isinstance(rows,list),"actual CPU prefix rows missing")
    actual={}
    for row in rows:
        require(isinstance(row,dict) and isinstance(row.get("extra_key"),str),"invalid CPU prefix row")
        require(row["extra_key"] not in actual,"duplicate actual CPU prefix key")
        actual[row["extra_key"]]=row
    expected=trace["prefixes"]
    require(set(actual)==set(expected),"actual CPU static prefix set differs from trace")
    total=sum(p["token_count"] for p in expected.values())
    require(state.get("actual_host_tokens")==total,"actual CPU token count differs from exact static-prefix set")
    require(total<=cpu_budget,"static prefixes exceed usable CPU budget")
    logical=state.get("actual_host_logical_bytes") if backend=="kvflow" else state.get("cpu",{}).get("tensor_logical_bytes")
    require(logical==total*kv_bytes,"actual CPU logical bytes differ from exact prefix tensors")
    allocated=integer(state.get("actual_host_allocated_bytes"),"actual_host_allocated_bytes")
    require(allocated>=logical,"actual CPU allocation smaller than actual logical tensor bytes")
    if backend=="topas":
        require(allocated<=cpu_budget*kv_bytes,"TOPAS actual CPU allocation exceeds common hard byte cap")
    else:
        capacity_bytes=integer(state.get("host_capacity_bytes"),"host_capacity_bytes")
        require(allocated==capacity_bytes,"native physical host allocation does not match reported actual capacity bytes")
        require(state.get("host_free_tokens")+total==cpu_budget,"native free+static slots do not equal usable CPU budget")
    for key,prefix in expected.items():
        row=actual[key]
        require(row.get("tokens")==prefix["token_count"],f"actual prefix length mismatch: {key}")
        require(row.get("token_sha256")==prefix["token_sha256"],f"actual prefix token hash mismatch: {key}")
        if backend=="kvflow":
            require(row.get("fully_on_host") is True,f"prefix is not fully on host: {key}")
            require(row.get("fully_on_gpu") is False,f"prefix remains on GPU: {key}")
            require(row.get("expected_tokens")==prefix["token_count"],f"native expected length mismatch: {key}")
            require(row.get("expected_token_sha256")==prefix["token_sha256"],f"native expected hash mismatch: {key}")
        else:
            require(row.get("token_count")==prefix["token_count"],f"CPU row token_count mismatch: {key}")
            require(row.get("tensor_logical_bytes")==prefix["token_count"]*kv_bytes,f"CPU tensor size mismatch: {key}")
    if backend=="kvflow":
        require(state.get("gpu_tokens")==0,"native GPU radix tokens remain")
        require(state.get("gpu_allocator_all_free") is True,"native GPU allocator is not completely free")
        require(state.get("allocator_free_tokens")==gpu_capacity,"native free GPU tokens differ from capacity")
        require(state.get("loading_nodes")==0,"native radix nodes are still loading")
        require(state.get("ongoing_write")==0 and state.get("ongoing_load")==0,"native read/write transfers remain")
    else:
        gpu=state.get("gpu",{})
        require(gpu.get("allocated_tokens")==0 and gpu.get("allocator_free_tokens")==gpu_capacity,
                "TOPAS GPU allocator accounting is not empty")
        require(gpu.get("active_agents")==[] and gpu.get("resident_prefixes")==[],
                "TOPAS active/resident prefixes remain")
        radix=gpu.get("radix",{})
        require(radix.get("nodes")==0 and radix.get("tokens")==0 and radix.get("locked_nodes")==0,
                "TOPAS radix tree is not empty/unlocked")
        require(state.get("waiting_requests")==0 and state.get("running_requests")==0,
                "TOPAS requests remain active")
        require(state.get("req_pool_free")==state.get("req_pool_capacity") and state.get("req_pool_capacity") is not None,
                "TOPAS request slots remain allocated")
    return actual


def load_provenance(config_manifest):
    if isinstance(config_manifest,(str,Path)):
        path=Path(config_manifest).resolve()
        return {"path":str(path),"sha256":file_sha256(path),"content":json.loads(path.read_text(encoding="utf-8"))}
    require(isinstance(config_manifest,dict),"an explicit launcher/config manifest is required")
    return {"path":None,"sha256":digest(config_manifest),"content":config_manifest}


async def prepare_cache(trace, transport, output_dir, *, backend, config_manifest,
                        gpu_capacity=18209, cpu_budget=36418, page_size=1, kv_bytes=262144,
                        control_idle_timeout=30.0, control_poll_sec=.1):
    validate_trace(trace)
    require(backend in ("topas","kvflow"),"backend must be topas or kvflow")
    for value,name in ((gpu_capacity,"gpu_capacity"),(cpu_budget,"cpu_budget"),(page_size,"page_size"),(kv_bytes,"kv_bytes")):
        integer(value,name,1)
    require(page_size==1,"this exact-prefix protocol requires page_size=1")
    require(control_idle_timeout>=0 and control_poll_sec>=0,"invalid control idle wait")
    provenance=load_provenance(config_manifest)
    prefixes=trace["prefixes"]
    total=sum(p["token_count"] for p in prefixes.values())
    require(total<=cpu_budget,"trace static prefixes exceed common CPU budget")
    require(all(p["token_count"]+1<=gpu_capacity for p in prefixes.values()),
            "a single prefix plus warm output cannot fit common GPU budget")
    require(len({p["input_ids"][0] for p in prefixes.values()})==len(prefixes),
            "common trace must encode disjoint namespaces with distinct first tokens")
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=False)
    (out/"rpc").mkdir()
    journal=(out/"preparation_events.jsonl").open("x",encoding="utf-8")
    counter=0
    endpoint=f"/research/{backend}/control"
    receipt={"schema":RECEIPT_SCHEMA,"verified":False,"preparation_mode":MODE,
             "trace_sha256":trace["trace_sha256"],"backend":backend,
             "config_manifest_sha256":provenance["sha256"]}
    (out/"preparation_manifest.json").write_text(json.dumps({
        **receipt,"gpu_kv_capacity_tokens_requested":gpu_capacity,"cpu_budget_tokens_requested":cpu_budget,
        "page_size_requested":page_size,"kv_bytes_per_token_requested":kv_bytes,
        "prefix_token_counts_requested":{k:p["token_count"] for k,p in prefixes.items()},
        "prefix_hashes_requested":{k:p["token_sha256"] for k,p in prefixes.items()},
        "config_manifest":provenance,"client_sha256":file_sha256(Path(__file__)),
        "generate_retry_policy":"never","warmup_in_timed_replay":False},ensure_ascii=False,indent=2),encoding="utf-8")

    async def post(path,payload,label):
        nonlocal counter
        index=counter;counter+=1
        record={"index":index,"label":label,"path":path,"request":payload,"started_epoch":time.time()}
        started=time.perf_counter()
        try:
            result=await transport.post(path,payload)
            record["raw_response"]=result
            return result
        except BaseException as exc:
            record["error"]=repr(exc)
            if hasattr(exc,"http_status"):
                record["http_status"]=exc.http_status;record["http_body"]=exc.http_body
            raise
        finally:
            record["wall_seconds"]=time.perf_counter()-started
            name=f"{index:04d}_{label}.json"
            (out/"rpc"/name).write_text(json.dumps(record,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
            journal.write(json.dumps({"index":index,"label":label,"path":path,"file":"rpc/"+name,
                                      "success":"raw_response" in record,"wall_seconds":record["wall_seconds"]})+"\n")
            journal.flush()

    async def control(payload,label,allow_idle_retry=False):
        deadline=time.monotonic()+control_idle_timeout
        attempt=0
        while True:
            try:
                response=await post(endpoint,payload,label+f"_attempt{attempt}")
                state=unwrap_control(backend,response)
                return state,response
            except Exception as exc:
                diagnostic=str(exc)+" "+str(getattr(exc,"http_body",""))
                is_idle=any(message in diagnostic.lower() for message in IDLE_MESSAGES)
                if not allow_idle_retry or not is_idle or time.monotonic()>=deadline:
                    raise
                await asyncio.sleep(control_poll_sec)
                attempt+=1

    try:
        items=[{"extra_key":key,"prefix_id":key,"input_ids":list(prefixes[key]["input_ids"]),
                "token_count":prefixes[key]["token_count"],"token_sha256":prefixes[key]["token_sha256"]}
               for key in sorted(prefixes)]
        configured,configure_response=await control({"command":"configure","items":items,
                                                     "cpu_budget_tokens":cpu_budget,"kv_bytes_per_token":kv_bytes},"configure")
        validate_capacity(configured,backend=backend,gpu_capacity=gpu_capacity,cpu_budget=cpu_budget,page_size=page_size,kv_bytes=kv_bytes)
        agent_by_prefix={key:str(i) for i,key in enumerate(sorted(prefixes))}
        if backend=="kvflow":
            reported=configure_response["control"][0].get("agent_by_prefix")
            require(reported==agent_by_prefix,"native configured agent mapping differs from stable sorted prefix mapping")
        for key in sorted(prefixes):
            prefix=prefixes[key]
            custom={"preparation_only":True,"kvflow_fixed_prefix_tokens":prefix["token_count"],
                    "kvflow_logical_prefix":key} if backend=="kvflow" else {"preparation_only":True,"topas_cache_warmup":True}
            payload={"input_ids":list(prefix["input_ids"]),"extra_key":key,"stream":False,
                     "sampling_params":{"temperature":0.0,"top_k":1,"max_new_tokens":1,
                                        "min_new_tokens":1,"ignore_eos":True,"custom_params":custom}}
            if backend=="kvflow":
                payload["agent_id"]=agent_by_prefix[key]
            response=await post("/generate",payload,"warm_"+digest(key)[:12])
            meta=response.get("meta_info",{}) if isinstance(response,dict) else {}
            require(type(meta.get("prompt_tokens")) is int and meta["prompt_tokens"]==prefix["token_count"],
                    f"prefix-only warm actual input length mismatch: {key}")
            require(type(meta.get("completion_tokens")) is int and meta["completion_tokens"]==1,
                    f"prefix-only warm actual output length mismatch: {key}")
            if backend=="kvflow":
                await control({"command":"backup_static_prefix","extra_key":key},"backup_"+digest(key)[:12],True)
        finalized,final_response=await control({"command":"finalize_host_warm"},"finalize",True)
        if backend=="kvflow":
            require(final_response["control"][0].get("verified") is True,"native finalization acknowledgement not verified")
        validate_final_state(finalized,trace,backend=backend,gpu_capacity=gpu_capacity,cpu_budget=cpu_budget,page_size=page_size,kv_bytes=kv_bytes)
        if backend=="topas":
            reset_state,_=await control({"command":"reset_scheduler_only"},"reset_scheduler_only",True)
            require(reset_state.get("warmup_statistics_excluded") is True,"TOPAS warmup reset not acknowledged")
            validate_final_state(reset_state,trace,backend=backend,gpu_capacity=gpu_capacity,cpu_budget=cpu_budget,page_size=page_size,kv_bytes=kv_bytes)
        final_state,snapshot_response=await control({"command":"snapshot"},"boundary_snapshot")
        actual=validate_final_state(final_state,trace,backend=backend,gpu_capacity=gpu_capacity,cpu_budget=cpu_budget,page_size=page_size,kv_bytes=kv_bytes)
        receipt.update({
            "verified":True,"gpu_kv_capacity_tokens":final_state["effective_gpu_capacity_tokens"],
            "cpu_budget_tokens":final_state["cpu_budget_tokens"],"page_size":final_state["page_size"],
            "kv_bytes_per_token":kv_bytes,"cpu_budget_bytes":cpu_budget*kv_bytes,
            "prefix_hashes":{k:actual[k]["token_sha256"] for k in sorted(actual)},
            "prefix_token_counts":{k:actual[k]["tokens"] for k in sorted(actual)},
            "actual_host_tokens":final_state["actual_host_tokens"],
            "actual_host_allocated_bytes":final_state["actual_host_allocated_bytes"],
            "actual_host_logical_bytes":total*kv_bytes,
            "host_capacity_actual_bytes":final_state.get("host_capacity_bytes",final_state["actual_host_allocated_bytes"]),
            "host_capacity_actual_tokens":final_state.get("host_capacity_tokens"),
            "usable_host_capacity_tokens":final_state.get("usable_host_capacity_tokens",cpu_budget),
            "gpu_allocated_tokens":final_state["gpu_allocated_tokens"],
            "pending_transfers":final_state["pending_transfers"],"prefix_only_warm_calls":len(prefixes),
            "agent_by_prefix":agent_by_prefix if backend=="kvflow" else None,
            "final_state_sha256":digest(final_state),"raw_boundary_state":final_state,
            "warmup_in_timed_replay":False,"completed_epoch":time.time(),
            "allocation_disclosure":"TOPAS stores exact CPU snapshots; KVFlow physically preallocates a native host pool. Usable token ceilings match; physical allocation bytes are reported rather than assumed equal."})
        (out/"cache_receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf-8")
        return receipt
    except BaseException as exc:
        receipt["error"]=repr(exc)
        (out/"cache_receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf-8")
        (out/"preparation_failure.json").write_text(json.dumps({"error":repr(exc),"traceback":traceback.format_exc()},ensure_ascii=False,indent=2),encoding="utf-8")
        raise
    finally:
        journal.close()


async def _main(args):
    import aiohttp
    trace=json.loads(args.trace.read_text(encoding="utf-8"))
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        receipt=await prepare_cache(trace,HTTPTransport(session,args.base_url,args.timeout_sec),args.output_dir,
                                    backend=args.backend,config_manifest=args.config_manifest,
                                    gpu_capacity=args.gpu_capacity_tokens,cpu_budget=args.cpu_budget_tokens,
                                    page_size=args.page_size,kv_bytes=args.kv_bytes_per_token,
                                    control_idle_timeout=args.control_idle_timeout_sec)
    print(json.dumps({k:receipt[k] for k in ("schema","verified","preparation_mode","trace_sha256","gpu_kv_capacity_tokens","cpu_budget_tokens","actual_host_tokens","actual_host_allocated_bytes","gpu_allocated_tokens","pending_transfers")},ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace",type=Path,required=True)
    parser.add_argument("--backend",choices=["topas","kvflow"],required=True)
    parser.add_argument("--base-url",required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--config-manifest",type=Path,required=True)
    parser.add_argument("--gpu-capacity-tokens",type=int,default=18209)
    parser.add_argument("--cpu-budget-tokens",type=int,default=36418)
    parser.add_argument("--page-size",type=int,default=1)
    parser.add_argument("--kv-bytes-per-token",type=int,default=262144)
    parser.add_argument("--timeout-sec",type=float,default=3600)
    parser.add_argument("--control-idle-timeout-sec",type=float,default=30)
    args=parser.parse_args()
    asyncio.run(_main(args))


if __name__=="__main__":
    main()
