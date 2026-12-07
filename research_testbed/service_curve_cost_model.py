#!/usr/bin/env python3
"""Cost model backed by profile_llm_service_curve.py output.

The model reads a service-curve JSON profile and exposes small, deterministic
estimators for scheduler use:

* prefill latency as a function of uncached/prefill tokens and prefill batch
  size;
* decode step latency as a function of running decode concurrency and context
  length.

The profile itself is intentionally bucketized. This module performs simple
piecewise-linear interpolation between profiled buckets and conservative edge
extrapolation when a query lies outside the profiled range.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROFILE_PATH = (
    _ROOT
    / "research_testbed"
    / "results"
    / "service_curve_profile"
    / "service_curve_latest.json"
)


def _stat(row: Dict[str, Any], field: str, stat_name: str) -> float:
    value = row.get(field, {})
    if not isinstance(value, dict) or stat_name not in value:
        raise ValueError(f"missing {field}.{stat_name} in service curve row")
    out = float(value[stat_name])
    if not math.isfinite(out):
        raise ValueError(f"non-finite {field}.{stat_name}: {out!r}")
    return out


def _positive(value: float, *, default: float = 0.0) -> float:
    if not math.isfinite(value) or value < 0:
        return default
    return value


def _bracket(sorted_values: Sequence[float], x: float) -> Tuple[float, float]:
    if not sorted_values:
        raise ValueError("cannot bracket an empty sequence")
    if len(sorted_values) == 1:
        return sorted_values[0], sorted_values[0]
    if x <= sorted_values[0]:
        return sorted_values[0], sorted_values[1]
    if x >= sorted_values[-1]:
        return sorted_values[-2], sorted_values[-1]
    for lo, hi in zip(sorted_values, sorted_values[1:]):
        if lo <= x <= hi:
            return lo, hi
    return sorted_values[-2], sorted_values[-1]


def _linear(x: float, x0: float, y0: float, x1: float, y1: float) -> float:
    if x0 == x1:
        return y0
    return y0 + (x - x0) * (y1 - y0) / (x1 - x0)


def _interp_points(points: Sequence[Tuple[float, float]], x: float) -> float:
    """Piecewise-linear interpolation/extrapolation over (x, y) points."""
    if not points:
        raise ValueError("cannot interpolate an empty point set")
    points_sorted = sorted((float(px), float(py)) for px, py in points)
    if len(points_sorted) == 1:
        return points_sorted[0][1]
    xs = [p[0] for p in points_sorted]
    lo, hi = _bracket(xs, float(x))
    y0 = next(y for px, y in points_sorted if px == lo)
    y1 = next(y for px, y in points_sorted if px == hi)
    return _positive(_linear(float(x), lo, y0, hi, y1))


@dataclass(frozen=True)
class PrefillCurvePoint:
    batch_size: int
    actual_prefill_tokens: float
    latency_sec: float


@dataclass(frozen=True)
class DecodeCurvePoint:
    concurrency: int
    context_tokens: float
    step_latency_sec: float


@dataclass(frozen=True)
class ServiceCurveCostModel:
    """Profile-backed LLM service cost estimator."""

    prefill_points: Tuple[PrefillCurvePoint, ...]
    decode_points: Tuple[DecodeCurvePoint, ...]
    source_path: Optional[str] = None
    stat_name: str = "median"

    @classmethod
    def from_json(
        cls,
        path: str | Path = DEFAULT_PROFILE_PATH,
        *,
        stat_name: str = "median",
    ) -> "ServiceCurveCostModel":
        profile_path = Path(path)
        data = json.loads(profile_path.read_text(encoding="utf-8"))
        return cls.from_profile_dict(
            data, source_path=str(profile_path), stat_name=stat_name
        )

    @classmethod
    def from_profile_dict(
        cls,
        data: Dict[str, Any],
        *,
        source_path: Optional[str] = None,
        stat_name: str = "median",
    ) -> "ServiceCurveCostModel":
        summary = data.get("summary", {})
        if not isinstance(summary, dict):
            raise ValueError("service curve profile missing summary object")

        prefill_rows = summary.get("prefill", [])
        decode_rows = summary.get("decode", [])
        if not isinstance(prefill_rows, list) or not isinstance(decode_rows, list):
            raise ValueError("service curve summary.prefill/decode must be lists")

        prefill_points: List[PrefillCurvePoint] = []
        for row in prefill_rows:
            if not isinstance(row, dict):
                continue
            batch_size = int(row["batch_size"])
            actual_tokens = _stat(row, "actual_prefill_tokens", stat_name)
            latency_sec = _stat(row, "prefill_latency_sec", stat_name)
            if batch_size > 0 and actual_tokens >= 0 and latency_sec >= 0:
                prefill_points.append(
                    PrefillCurvePoint(batch_size, actual_tokens, latency_sec)
                )

        decode_points: List[DecodeCurvePoint] = []
        for row in decode_rows:
            if not isinstance(row, dict):
                continue
            concurrency = int(row["concurrency"])
            context_tokens = _stat(row, "prompt_tokens", stat_name)
            itl_ms = _stat(row, "median_itl_ms", stat_name)
            if concurrency > 0 and context_tokens >= 0 and itl_ms >= 0:
                decode_points.append(
                    DecodeCurvePoint(concurrency, context_tokens, itl_ms / 1000.0)
                )

        if not prefill_points:
            raise ValueError("service curve profile contains no prefill points")
        if not decode_points:
            raise ValueError("service curve profile contains no decode points")

        return cls(
            prefill_points=tuple(prefill_points),
            decode_points=tuple(decode_points),
            source_path=source_path,
            stat_name=stat_name,
        )

    @property
    def profiled_prefill_batch_sizes(self) -> Tuple[int, ...]:
        return tuple(sorted({p.batch_size for p in self.prefill_points}))

    @property
    def profiled_decode_concurrency(self) -> Tuple[int, ...]:
        return tuple(sorted({p.concurrency for p in self.decode_points}))

    def estimate_prefill_sec(
        self,
        actual_prefill_tokens: int | float,
        batch_size: int,
    ) -> float:
        """Estimate prefill latency in seconds.

        ``actual_prefill_tokens`` is the uncached token count for the candidate
        prefill batch item or aggregate bucket being modeled. ``batch_size`` is
        the number of requests in the candidate prefill batch.
        """
        tokens = float(actual_prefill_tokens)
        if tokens <= 0:
            return 0.0
        batch = max(1, int(batch_size))
        batch_sizes = [float(x) for x in self.profiled_prefill_batch_sizes]
        b0, b1 = _bracket(batch_sizes, float(batch))
        y0 = self._estimate_prefill_for_exact_batch(int(b0), tokens)
        y1 = self._estimate_prefill_for_exact_batch(int(b1), tokens)
        return _positive(_linear(float(batch), b0, y0, b1, y1))

    def _estimate_prefill_for_exact_batch(self, batch_size: int, tokens: float) -> float:
        points = [
            (p.actual_prefill_tokens, p.latency_sec)
            for p in self.prefill_points
            if p.batch_size == batch_size
        ]
        return _interp_points(points, tokens)

    def estimate_decode_step_sec(
        self,
        concurrency: int,
        context_tokens: int | float,
    ) -> float:
        """Estimate per-request decode step latency in seconds."""
        conc = max(1, int(concurrency))
        ctx = max(0.0, float(context_tokens))
        conc_values = [float(x) for x in self.profiled_decode_concurrency]
        c0, c1 = _bracket(conc_values, float(conc))
        y0 = self._estimate_decode_for_exact_concurrency(int(c0), ctx)
        y1 = self._estimate_decode_for_exact_concurrency(int(c1), ctx)
        return _positive(_linear(float(conc), c0, y0, c1, y1))

    def _estimate_decode_for_exact_concurrency(
        self, concurrency: int, context_tokens: float
    ) -> float:
        points = [
            (p.context_tokens, p.step_latency_sec)
            for p in self.decode_points
            if p.concurrency == concurrency
        ]
        return _interp_points(points, context_tokens)

    def estimate_decode_sec(
        self,
        output_tokens: int | float,
        *,
        concurrency: int,
        context_tokens: int | float,
    ) -> float:
        """Estimate decode latency for a request in seconds."""
        tokens = float(output_tokens)
        if tokens <= 0:
            return 0.0
        return tokens * self.estimate_decode_step_sec(concurrency, context_tokens)

    def estimate_preempt_waste_sec(
        self,
        decoded_tokens: int | float,
        *,
        concurrency: int,
        context_tokens: int | float,
    ) -> float:
        """Estimate wasted decode compute if a running request is retracted."""
        return self.estimate_decode_sec(
            decoded_tokens,
            concurrency=concurrency,
            context_tokens=context_tokens,
        )

    def to_debug_dict(self) -> Dict[str, Any]:
        return {
            "source_path": self.source_path,
            "stat_name": self.stat_name,
            "prefill_points": len(self.prefill_points),
            "decode_points": len(self.decode_points),
            "prefill_batch_sizes": list(self.profiled_prefill_batch_sizes),
            "decode_concurrency": list(self.profiled_decode_concurrency),
        }


def load_default_cost_model(
    *,
    stat_name: str = "median",
    path: str | Path = DEFAULT_PROFILE_PATH,
) -> ServiceCurveCostModel:
    return ServiceCurveCostModel.from_json(path, stat_name=stat_name)


__all__ = [
    "DEFAULT_PROFILE_PATH",
    "DecodeCurvePoint",
    "PrefillCurvePoint",
    "ServiceCurveCostModel",
    "load_default_cost_model",
]
