"""Request service accounting for reconstructed TOPAS task progress.

GPU event pairs are recorded on the worker's existing stream. This module only
reads their duration after the ordinary output processor has resolved its result;
it never synchronizes CUDA. A request receives the batch's elapsed GPU activity,
including each prefill chunk and decode step in its current successful attempt.
"""
from dataclasses import dataclass
import math
import os


def enabled():
    return os.environ.get("TOPAS_ADMISSION_MODE", "").strip().lower() == "task_lp"


def params(req):
    value = getattr(getattr(req, "sampling_params", None), "custom_params", None)
    return value if isinstance(value, dict) else {}


def is_warmup(req):
    return params(req).get("topas_cache_warmup") is True


@dataclass
class ServiceTicket:
    request_epochs: tuple
    start_event: object = None
    end_event: object = None


def make_ticket(reqs):
    """Snapshot object identity and attempt before work enters the overlap queue."""
    if not enabled() or not reqs:
        return None
    warm = [is_warmup(req) for req in reqs]
    if any(warm):
        if not all(warm):
            raise RuntimeError("TOPAS cache warmup and measured requests cannot share a batch")
        return None
    return ServiceTicket(tuple((req, int(getattr(req, "_topas_service_epoch", 0))) for req in reqs))


def result_participants(ticket):
    """Exclude aborts, retractions and an extra overlapped result after finish."""
    if ticket is None:
        return ()
    return tuple((req, epoch) for req, epoch in ticket.request_epochs
                 if epoch == int(getattr(req, "_topas_service_epoch", 0))
                 and not getattr(req, "is_retracted", False)
                 and getattr(req, "finished_reason", None) is None)


def commit_result(ticket, participants, complete, abort_type):
    """Called only after the native result processor's existing CPU copy wait."""
    if ticket is None:
        return
    if ticket.start_event is None or ticket.end_event is None:
        raise RuntimeError("TOPAS measured batch is missing its worker GPU events")
    # No .synchronize() or polling: native result processing already waited for
    # the output copy ordered after the end event on the same worker stream.
    elapsed = float(ticket.start_event.elapsed_time(ticket.end_event)) / 1000.0
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError("TOPAS GPU service duration must be finite and positive")
    for req, epoch in participants:
        if epoch != int(getattr(req, "_topas_service_epoch", 0)) or getattr(req, "is_retracted", False):
            continue
        req._topas_gpu_service_seconds = float(getattr(req, "_topas_gpu_service_seconds", 0.0)) + elapsed
        reason = getattr(req, "finished_reason", None)
        if reason is None or isinstance(reason, abort_type):
            continue
        if getattr(req, "_topas_service_completion_epoch", None) == epoch:
            continue
        complete(req, req._topas_gpu_service_seconds)
        req._topas_service_completion_epoch = epoch


def reset_retracted_attempt(req):
    """Discard unsuccessful attempt service and conditional admission credit."""
    if not enabled() or is_warmup(req):
        return
    req._topas_service_epoch = int(getattr(req, "_topas_service_epoch", 0)) + 1
    req._topas_gpu_service_seconds = 0.0
    for name in ("_topas_task_credit", "_topas_service_completion_epoch"):
        if hasattr(req, name):
            delattr(req, name)
