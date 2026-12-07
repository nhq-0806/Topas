#!/usr/bin/env python3
"""Profile SGLang prefill and decode service curves.

This script is intentionally HTTP-level: it does not import SGLang internals
or require a GPU inside the client process. It measures the server currently
running at --base-url and writes a JSON profile usable by the scheduler cost
model.

Prefill profiling:
  - sends one /generate request with text=[...] and extra_key=[...] so the
    server schedules a batch-shaped prefill;
  - uses meta_info.prefill_latency and prompt/cached token counts;
  - varies batch size and prompt size.

Decode profiling:
  - sends concurrent streaming /generate requests;
  - uses inter-token latencies (ITL) after TTFT to estimate decode step cost;
  - varies concurrency, context size, and output length.

Example:
  python research_testbed/profile_llm_service_curve.py \
      --base-url http://127.0.0.1:30000 \
      --profile both \
      --rounds 3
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


_FILLER = (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa "
    "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega "
)


@dataclass
class PrefillSample:
    round_id: int
    batch_size: int
    target_chars: int
    item_index: int
    wall_time_sec: float
    prompt_tokens: int
    cached_tokens: int
    actual_prefill_tokens: int
    completion_tokens: int
    prefill_latency_sec: float
    prefill_latency_source: str


@dataclass
class DecodeSample:
    round_id: int
    concurrency: int
    context_chars: int
    output_tokens_target: int
    request_index: int
    success: bool
    latency_sec: float
    ttft_sec: float
    output_tokens: int
    prompt_tokens: int
    cached_tokens: int
    prefill_latency_sec: Optional[float]
    mean_itl_ms: Optional[float]
    median_itl_ms: Optional[float]
    p95_itl_ms: Optional[float]
    decode_tokens_per_sec: Optional[float]
    error: str = ""


def parse_int_list(text: str) -> List[int]:
    vals: List[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(int(part))
    if not vals:
        raise ValueError("expected a non-empty comma-separated integer list")
    return vals


def percentile(vals: Sequence[float], p: float) -> float:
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
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def stats(vals: Iterable[float]) -> Dict[str, float]:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not xs:
        return {}
    return {
        "n": float(len(xs)),
        "mean": statistics.mean(xs),
        "median": statistics.median(xs),
        "stdev": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "min": min(xs),
        "max": max(xs),
        "p05": percentile(xs, 5.0),
        "p95": percentile(xs, 95.0),
        "p99": percentile(xs, 99.0),
    }


def build_filler_text(target_chars: int, *, tag: str) -> str:
    target_chars = max(target_chars, len(tag) + 1)
    remaining = target_chars - len(tag)
    body = (_FILLER * (remaining // len(_FILLER) + 1))[:remaining]
    return tag + body


def make_timeout(sec: Optional[float]) -> aiohttp.ClientTimeout:
    if sec is None or sec <= 0:
        return aiohttp.ClientTimeout(total=None)
    return aiohttp.ClientTimeout(total=float(sec))


def remove_sse_prefix(text: str) -> str:
    if text.startswith("data: "):
        return text[len("data: "):]
    if text.startswith("data:"):
        return text[len("data:"):]
    return text


def extract_meta(item: Dict[str, Any]) -> Dict[str, Any]:
    meta = item.get("meta_info", {}) or {}
    prompt_tokens = int(meta.get("prompt_tokens", 0) or 0)
    cached_tokens = min(int(meta.get("cached_tokens", 0) or 0), prompt_tokens)
    completion_tokens = int(meta.get("completion_tokens", 0) or 0)
    prefill_latency = meta.get("prefill_latency")
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "actual_prefill_tokens": max(0, prompt_tokens - cached_tokens),
        "completion_tokens": completion_tokens,
        "prefill_latency_sec": (
            float(prefill_latency) if prefill_latency is not None else None
        ),
        "prefill_latency_source": (
            "meta_info.prefill_latency" if prefill_latency is not None else "missing"
        ),
    }


async def post_json(
    session: aiohttp.ClientSession,
    method: str,
    url: str,
    *,
    timeout: aiohttp.ClientTimeout,
    json_body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, str]:
    async with session.request(method, url, json=json_body, timeout=timeout) as resp:
        return resp.status, await resp.text()


async def flush_cache(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    timeout_sec: float,
    max_wait_sec: float = 90.0,
) -> None:
    url = f"{base_url.rstrip('/')}/flush_cache"
    timeout = make_timeout(timeout_sec)
    deadline = time.perf_counter() + max_wait_sec
    last_status: Any = None
    last_body = ""
    while time.perf_counter() <= deadline:
        try:
            status, body = await post_json(session, "POST", url, timeout=timeout)
            if status == 200:
                return
            last_status = status
            last_body = body
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last_status = "network_error"
            last_body = repr(exc)
        await asyncio.sleep(1.0)
    raise RuntimeError(
        f"flush_cache failed after {max_wait_sec:.0f}s "
        f"(last={last_status}): {last_body[:300]}"
    )


async def probe_server_alive(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    timeout_sec: float,
) -> None:
    url = f"{base_url.rstrip('/')}/generate"
    payload = {
        "text": "service-curve-ping",
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": 1,
            "ignore_eos": True,
        },
        "stream": False,
    }
    status, body = await post_json(
        session, "POST", url, timeout=make_timeout(timeout_sec), json_body=payload
    )
    if status != 200:
        raise RuntimeError(f"server liveness probe failed HTTP {status}: {body[:300]}")


async def run_prefill_case(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    round_id: int,
    batch_size: int,
    target_chars: int,
    timeout_sec: float,
    extra_key_prefix: str,
) -> List[PrefillSample]:
    texts = [
        build_filler_text(
            target_chars,
            tag=(
                f"[profile=prefill round={round_id} bs={batch_size} "
                f"chars={target_chars} idx={i}] "
            ),
        )
        for i in range(batch_size)
    ]
    extra_keys = [
        f"{extra_key_prefix}_prefill_r{round_id}_c{target_chars}_b{batch_size}_{i}"
        for i in range(batch_size)
    ]
    payload = {
        "text": texts,
        "extra_key": extra_keys,
        "sampling_params": {
            "temperature": 0.0,
            "top_k": 1,
            "max_new_tokens": 1,
            "min_new_tokens": 1,
            "ignore_eos": True,
        },
        "stream": False,
    }
    url = f"{base_url.rstrip('/')}/generate"
    start = time.perf_counter()
    status, body = await post_json(
        session, "POST", url, timeout=make_timeout(timeout_sec), json_body=payload
    )
    wall = time.perf_counter() - start
    if status != 200:
        raise RuntimeError(f"prefill /generate HTTP {status}: {body[:500]}")
    data = json.loads(body)
    items = data if isinstance(data, list) else [data]
    if len(items) != batch_size:
        raise RuntimeError(
            f"prefill response length {len(items)} != batch size {batch_size}"
        )
    out: List[PrefillSample] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise RuntimeError(f"prefill response item {i} is not a dict")
        meta = extract_meta(item)
        if meta["prefill_latency_sec"] is None:
            raise RuntimeError("server response missing meta_info.prefill_latency")
        out.append(
            PrefillSample(
                round_id=round_id,
                batch_size=batch_size,
                target_chars=target_chars,
                item_index=i,
                wall_time_sec=wall,
                prompt_tokens=meta["prompt_tokens"],
                cached_tokens=meta["cached_tokens"],
                actual_prefill_tokens=meta["actual_prefill_tokens"],
                completion_tokens=meta["completion_tokens"],
                prefill_latency_sec=float(meta["prefill_latency_sec"]),
                prefill_latency_source=meta["prefill_latency_source"],
            )
        )
    return out


async def run_decode_one(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    round_id: int,
    concurrency: int,
    context_chars: int,
    output_tokens: int,
    request_index: int,
    timeout_sec: float,
    extra_key_prefix: str,
) -> DecodeSample:
    text = build_filler_text(
        context_chars,
        tag=(
            f"[profile=decode round={round_id} conc={concurrency} "
            f"ctx={context_chars} out={output_tokens} idx={request_index}] "
        ),
    )
    payload = {
        "text": text,
        "extra_key": (
            f"{extra_key_prefix}_decode_r{round_id}_c{context_chars}_"
            f"o{output_tokens}_n{concurrency}_{request_index}"
        ),
        "sampling_params": {
            "temperature": 0.0,
            "top_k": 1,
            "max_new_tokens": int(output_tokens),
            "min_new_tokens": int(output_tokens),
            "ignore_eos": True,
        },
        "stream": True,
    }
    url = f"{base_url.rstrip('/')}/generate"
    start = time.perf_counter()
    most_recent = start
    ttft = 0.0
    itl_sec: List[float] = []
    last_completion = 0
    latest_meta: Dict[str, Any] = {}
    try:
        async with session.post(
            url, json=payload, timeout=make_timeout(timeout_sec)
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise RuntimeError(f"decode /generate HTTP {resp.status}: {body[:500]}")
            async for raw in resp.content:
                chunk = raw.strip()
                if not chunk:
                    continue
                text_chunk = remove_sse_prefix(chunk.decode("utf-8"))
                if text_chunk == "[DONE]":
                    continue
                data = json.loads(text_chunk)
                if not isinstance(data, dict):
                    continue
                meta = data.get("meta_info", {}) or {}
                latest_meta = meta
                completion = int(meta.get("completion_tokens", 0) or 0)
                if completion <= last_completion:
                    continue
                now = time.perf_counter()
                if ttft == 0.0:
                    ttft = now - start
                else:
                    new_tokens = completion - last_completion
                    per_token = (now - most_recent) / max(1, new_tokens)
                    itl_sec.extend([per_token] * new_tokens)
                most_recent = now
                last_completion = completion
    except Exception as exc:
        latency = time.perf_counter() - start
        return DecodeSample(
            round_id=round_id,
            concurrency=concurrency,
            context_chars=context_chars,
            output_tokens_target=output_tokens,
            request_index=request_index,
            success=False,
            latency_sec=latency,
            ttft_sec=ttft,
            output_tokens=last_completion,
            prompt_tokens=0,
            cached_tokens=0,
            prefill_latency_sec=None,
            mean_itl_ms=None,
            median_itl_ms=None,
            p95_itl_ms=None,
            decode_tokens_per_sec=None,
            error=repr(exc),
        )

    latency = time.perf_counter() - start
    prompt_tokens = int(latest_meta.get("prompt_tokens", 0) or 0)
    cached_tokens = min(int(latest_meta.get("cached_tokens", 0) or 0), prompt_tokens)
    prefill_latency = latest_meta.get("prefill_latency")
    itl_ms = [x * 1000.0 for x in itl_sec]
    decode_tps = (
        1000.0 / statistics.mean(itl_ms)
        if itl_ms and statistics.mean(itl_ms) > 0
        else None
    )
    return DecodeSample(
        round_id=round_id,
        concurrency=concurrency,
        context_chars=context_chars,
        output_tokens_target=output_tokens,
        request_index=request_index,
        success=True,
        latency_sec=latency,
        ttft_sec=ttft,
        output_tokens=last_completion,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        prefill_latency_sec=(
            float(prefill_latency) if prefill_latency is not None else None
        ),
        mean_itl_ms=statistics.mean(itl_ms) if itl_ms else None,
        median_itl_ms=statistics.median(itl_ms) if itl_ms else None,
        p95_itl_ms=percentile(itl_ms, 95.0) if itl_ms else None,
        decode_tokens_per_sec=decode_tps,
    )


async def run_decode_case(
    session: aiohttp.ClientSession,
    base_url: str,
    *,
    round_id: int,
    concurrency: int,
    context_chars: int,
    output_tokens: int,
    timeout_sec: float,
    extra_key_prefix: str,
) -> List[DecodeSample]:
    tasks = [
        asyncio.create_task(
            run_decode_one(
                session,
                base_url,
                round_id=round_id,
                concurrency=concurrency,
                context_chars=context_chars,
                output_tokens=output_tokens,
                request_index=i,
                timeout_sec=timeout_sec,
                extra_key_prefix=extra_key_prefix,
            )
        )
        for i in range(concurrency)
    ]
    return await asyncio.gather(*tasks)


def summarize_prefill(samples: Sequence[PrefillSample]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[int, int], List[PrefillSample]] = {}
    for sample in samples:
        groups.setdefault((sample.batch_size, sample.target_chars), []).append(sample)
    rows: List[Dict[str, Any]] = []
    for (batch_size, target_chars), group in sorted(groups.items()):
        actual_tokens = [s.actual_prefill_tokens for s in group]
        lat_sec = [s.prefill_latency_sec for s in group]
        tok_per_sec = [
            (s.actual_prefill_tokens / s.prefill_latency_sec)
            for s in group
            if s.prefill_latency_sec > 0
        ]
        rows.append(
            {
                "batch_size": batch_size,
                "target_chars": target_chars,
                "samples": len(group),
                "prompt_tokens": stats(s.prompt_tokens for s in group),
                "actual_prefill_tokens": stats(actual_tokens),
                "prefill_latency_sec": stats(lat_sec),
                "actual_prefill_tokens_per_sec": stats(tok_per_sec),
            }
        )
    return rows


def summarize_decode(samples: Sequence[DecodeSample]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[int, int, int], List[DecodeSample]] = {}
    for sample in samples:
        groups.setdefault(
            (sample.concurrency, sample.context_chars, sample.output_tokens_target),
            [],
        ).append(sample)
    rows: List[Dict[str, Any]] = []
    for (concurrency, context_chars, output_tokens), group in sorted(groups.items()):
        ok = [s for s in group if s.success]
        rows.append(
            {
                "concurrency": concurrency,
                "context_chars": context_chars,
                "output_tokens_target": output_tokens,
                "samples": len(group),
                "successes": len(ok),
                "prompt_tokens": stats(s.prompt_tokens for s in ok),
                "output_tokens": stats(s.output_tokens for s in ok),
                "latency_sec": stats(s.latency_sec for s in ok),
                "ttft_sec": stats(s.ttft_sec for s in ok if s.ttft_sec > 0),
                "mean_itl_ms": stats(
                    s.mean_itl_ms for s in ok if s.mean_itl_ms is not None
                ),
                "median_itl_ms": stats(
                    s.median_itl_ms for s in ok if s.median_itl_ms is not None
                ),
                "p95_itl_ms": stats(
                    s.p95_itl_ms for s in ok if s.p95_itl_ms is not None
                ),
                "decode_tokens_per_sec_per_request": stats(
                    s.decode_tokens_per_sec
                    for s in ok
                    if s.decode_tokens_per_sec is not None
                ),
                "aggregate_decode_tokens_per_sec": stats(
                    (s.decode_tokens_per_sec or 0.0) * concurrency
                    for s in ok
                    if s.decode_tokens_per_sec is not None
                ),
                "errors": [s.error for s in group if not s.success][:5],
            }
        )
    return rows


async def run_profile(args: argparse.Namespace) -> Dict[str, Any]:
    timeout = make_timeout(args.timeout_sec)
    prefill_samples: List[PrefillSample] = []
    decode_samples: List[DecodeSample] = []

    async with aiohttp.ClientSession(timeout=timeout) as session:
        await probe_server_alive(session, args.base_url, timeout_sec=args.timeout_sec)

        if args.profile in ("prefill", "both"):
            for round_id in range(args.rounds):
                for batch_size in args.prefill_batch_sizes:
                    for target_chars in args.prefill_chars:
                        if args.flush_between:
                            await flush_cache(
                                session,
                                args.base_url,
                                timeout_sec=args.timeout_sec,
                            )
                            await asyncio.sleep(args.sleep_after_flush_sec)
                        print(
                            "[prefill] "
                            f"round={round_id + 1}/{args.rounds} "
                            f"batch={batch_size} chars={target_chars}",
                            flush=True,
                        )
                        prefill_samples.extend(
                            await run_prefill_case(
                                session,
                                args.base_url,
                                round_id=round_id,
                                batch_size=batch_size,
                                target_chars=target_chars,
                                timeout_sec=args.timeout_sec,
                                extra_key_prefix=args.extra_key_prefix,
                            )
                        )

        if args.profile in ("decode", "both"):
            for round_id in range(args.rounds):
                for concurrency in args.decode_concurrency:
                    for context_chars in args.decode_context_chars:
                        for output_tokens in args.decode_output_tokens:
                            if args.flush_between:
                                await flush_cache(
                                    session,
                                    args.base_url,
                                    timeout_sec=args.timeout_sec,
                                )
                                await asyncio.sleep(args.sleep_after_flush_sec)
                            print(
                                "[decode] "
                                f"round={round_id + 1}/{args.rounds} "
                                f"concurrency={concurrency} "
                                f"context_chars={context_chars} "
                                f"output_tokens={output_tokens}",
                                flush=True,
                            )
                            decode_samples.extend(
                                await run_decode_case(
                                    session,
                                    args.base_url,
                                    round_id=round_id,
                                    concurrency=concurrency,
                                    context_chars=context_chars,
                                    output_tokens=output_tokens,
                                    timeout_sec=args.timeout_sec,
                                    extra_key_prefix=args.extra_key_prefix,
                                )
                            )

    return {
        "schema_version": 1,
        "created_at_unix": time.time(),
        "config": {
            "base_url": args.base_url,
            "profile": args.profile,
            "rounds": args.rounds,
            "prefill_batch_sizes": args.prefill_batch_sizes,
            "prefill_chars": args.prefill_chars,
            "decode_concurrency": args.decode_concurrency,
            "decode_context_chars": args.decode_context_chars,
            "decode_output_tokens": args.decode_output_tokens,
            "flush_between": args.flush_between,
            "notes": [
                "Prefill latency uses server meta_info.prefill_latency in seconds.",
                "Decode latency uses streaming inter-token latency after TTFT.",
                "Token counts are observed from server meta_info, not assumed.",
            ],
        },
        "summary": {
            "prefill": summarize_prefill(prefill_samples),
            "decode": summarize_decode(decode_samples),
        },
        "raw": {
            "prefill": [asdict(x) for x in prefill_samples],
            "decode": [asdict(x) for x in decode_samples],
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument(
        "--profile",
        choices=["prefill", "decode", "both"],
        default="both",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--prefill-batch-sizes",
        type=parse_int_list,
        default=parse_int_list("1,2,4,8"),
        help="Comma-separated prefill batch sizes.",
    )
    parser.add_argument(
        "--prefill-chars",
        type=parse_int_list,
        default=parse_int_list("512,2048,8192,16384"),
        help="Comma-separated target prompt character counts.",
    )
    parser.add_argument(
        "--decode-concurrency",
        type=parse_int_list,
        default=parse_int_list("1,2,4,8"),
        help="Comma-separated concurrent streaming request counts.",
    )
    parser.add_argument(
        "--decode-context-chars",
        type=parse_int_list,
        default=parse_int_list("512,2048,8192"),
        help="Comma-separated target context character counts.",
    )
    parser.add_argument(
        "--decode-output-tokens",
        type=parse_int_list,
        default=parse_int_list("64,256"),
        help="Comma-separated forced output token counts.",
    )
    parser.add_argument("--timeout-sec", type=float, default=300.0)
    parser.add_argument("--sleep-after-flush-sec", type=float, default=0.5)
    parser.add_argument(
        "--no-flush-between",
        dest="flush_between",
        action="store_false",
        help="Do not flush the server cache between profile cases.",
    )
    parser.set_defaults(flush_between=True)
    parser.add_argument(
        "--extra-key-prefix",
        default="service_curve",
        help="Prefix for synthetic extra_key namespaces.",
    )
    parser.add_argument(
        "--result-dir",
        default=str(_ROOT / "research_testbed" / "results" / "service_curve_profile"),
    )
    return parser


def print_summary(result: Dict[str, Any]) -> None:
    prefill = result["summary"]["prefill"]
    decode = result["summary"]["decode"]
    if prefill:
        print("\nPrefill summary:")
        for row in prefill:
            lat = row["prefill_latency_sec"]
            tps = row["actual_prefill_tokens_per_sec"]
            print(
                "  "
                f"bs={row['batch_size']} chars={row['target_chars']} "
                f"lat_med={lat.get('median', float('nan')):.4f}s "
                f"tok/s_med={tps.get('median', float('nan')):.1f}"
            )
    if decode:
        print("\nDecode summary:")
        for row in decode:
            itl = row["median_itl_ms"]
            tps = row["aggregate_decode_tokens_per_sec"]
            print(
                "  "
                f"conc={row['concurrency']} ctx={row['context_chars']} "
                f"out={row['output_tokens_target']} "
                f"itl_med={itl.get('median', float('nan')):.2f}ms "
                f"agg_tok/s_med={tps.get('median', float('nan')):.1f} "
                f"ok={row['successes']}/{row['samples']}"
            )


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.rounds <= 0:
        raise SystemExit("--rounds must be positive")
    result = asyncio.run(run_profile(args))

    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = result_dir / f"service_curve_{ts}.json"
    latest_path = result_dir / "service_curve_latest.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with latest_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print_summary(result)
    print(f"\nWrote: {out_path}")
    print(f"Wrote: {latest_path}")


if __name__ == "__main__":
    main()
