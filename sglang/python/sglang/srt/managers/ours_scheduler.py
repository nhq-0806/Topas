"""Topas scheduler -- credit-balanced prefix-state scheduling.

RECONSTRUCTION: task_lp mode implements the current manuscript's task-level
expected remaining-path utility and conditional packing. Historical smith and
delta modes are preserved. This file is not the lost historical implementation.
Runtime must provide explicit workflow metadata and successful-service events.


Start with:
    ./start_sglang.sh topas

Score (AAAI 04_method.tex):
    Score_eta(S' | S_t) = U_base(S' | S_t) + eta * V_reuse(S' | S_t)

    U_base = J_admit - J_move - J_redo - J_revoke

    J_admit  = sum_{r in A} g_i(t) * q(t)^2 / E[T_r]
    J_move   = M(S'|S_t) * |{task(r) : r in A_in}|
    J_redo   = sum_{r in P} T_decode * y_r(t)
    J_revoke = sum_{r in P} lambda_r

    lambda_r is frozen when an admitted request first appears in the runtime's
    running batch. Completion settles it; preemption revokes it. Failed solver
    admissions therefore create no credit. ``q(t)`` is the workload service
    quantum (the online stage-time scale by default). The normalized admission
    value is a Smith-rule completion-rate surrogate: equal-age short requests
    rank above long requests, while its units remain seconds so it is
    comparable with movement and redo costs.

    Progress control:
        A candidate with P != empty is feasible only while a runtime-owned
        preemption credit is available. The executor consumes one credit after
        an actual nonempty retract and refills credits only after non-abort
        completions. This prevents zero-completion A -> B -> A livelock even
        when the one-step score changes after re-admission.

    Delta_prog(r,t) = Rhat_{i,v}(t) - Rhat+_{i,v}(r,t)
                    = E[ min(S - tau_e, d_r) | S > tau_e ]
        where S is the task's TOTAL inference time on stage v (sum over its
        ReAct-round requests, inter-round waits excluded), tau_e is the summed
        inference time of the rounds already done, and d_r is this round's
        expected service time. Estimated from a per-(agent,stage) empirical
        distribution learned online. (For chain3 with no ReAct and fixed
        decode length, tau_e=0 and this is the known stage time:
        prefill + max_new_tokens * T_decode.)

    M(R2|R1) = sum_{a in R_out} C_swap(a) + sum_{a in R_in} C_swap(a)
    A_in = {r in A_new : a(r) in R_in}   (only newly admitted requests whose
                                          prefix is newly swapped in wait for M)

Local search (Sec 4.5): candidate resident sets are enumerated when the agent
pool is small (bounded by workflow structure), else grown by marginal
expansion; the request-level K-neighborhood |Q_t\\Q_{t+1}| <= K and
|Q_{t+1}\\Q_t| <= K bounds preemptions and admissions per step (TOPAS_K).

Optional mechanisms (ablation switches):
    Future reuse (TOPAS_ENABLE_REUSE=0/1):
        D_future(a,t) = beta * sum_{p in pred(a)} |Run_p|
        V_reuse(S'|S_t) = sum_{a in R'} D_future(a,t) * C_swap(a)
        It enters Score directly. Current ready requests are excluded because
        their prefix sharing is already represented by the joint KV constraint.
        A prefix with no running or newly admitted request is never resident.
    Aging (TOPAS_RHO_AGE, 0 disables):
        g_i(t) = 1 + rho * log(1 + (t - a_i)/H_age)
        H_age maintained online as a moving average of observed stage times.
"""

import logging
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from sglang.srt.managers.topas_task_progress import TaskProgressTracker
from sglang.srt.managers.topas_joint_search import greedy_pack, hierarchical_sets, restricted_sets
from sglang.srt.managers.topas_request_first import sequential_request_first

logger = logging.getLogger(__name__)
SEARCH_MODE = os.environ.get("TOPAS_SEARCH_MODE", "full").strip().lower()
if SEARCH_MODE not in {"full", "restricted", "request_first"}:
    raise ValueError("TOPAS_SEARCH_MODE must be full, restricted, or request_first")
_last_request_first_stats = None
_last_physical_kv_oracle_stats = None


# ============================================================================
# Hyperparameters (from environment or defaults)
# ============================================================================

# --- Ablation switches ---------------------------------------------------
# eta in the paper: 0 removes future reuse, 1 enables it.
ENABLE_REUSE = int(os.environ.get("TOPAS_ENABLE_REUSE", "1"))
# Short-horizon predecessor contribution beta.
BETA_REUSE = float(os.environ.get("TOPAS_BETA", "0.3"))
# Sec 4.4: aging strength rho (0 = off)
RHO_AGE = float(os.environ.get("TOPAS_RHO_AGE", "1.0"))
# Initial value of H_age before any stage completes (seconds)
# When set to 0, uses trace-derived per-agent d_r from oldmeta traces_oldsop_50.jsonl
H_AGE_INIT = float(os.environ.get("TOPAS_H_AGE_INIT", "10.0"))
# EMA factor for online H_age / stage-time statistics
STAGE_STATS_EMA = float(os.environ.get("TOPAS_STAGE_EMA", "0.2"))

# Admission value. ``smith`` corrects the cold-start LPT bias of using
# Delta_prog directly (where Delta_prog approximately equals request service
# time). ``delta`` reproduces the previous paper-aligned ablation.
ADMISSION_MODE = os.environ.get("TOPAS_ADMISSION_MODE", "smith").strip().lower()
if ADMISSION_MODE not in {"smith", "delta", "task_lp"}:
    raise ValueError(
        "TOPAS_ADMISSION_MODE must be 'smith', 'delta', or 'task_lp', "
        f"got {ADMISSION_MODE!r}"
    )
if SEARCH_MODE == "request_first" and ADMISSION_MODE != "task_lp":
    raise ValueError("request_first requires explicit TOPAS_ADMISSION_MODE=task_lp")
# 0 uses the online global service scale H_age. A positive value pins the
# scale, which is useful for reproducible parameter sweeps.
SERVICE_QUANTUM_SEC = float(os.environ.get("TOPAS_SERVICE_QUANTUM_SEC", "0"))

# Trace-derived per-agent d_r for oldmeta workflow (Alice->Bob->Eve->Alex->Edward)
# Computed from traces_oldsop_50.jsonl: avg_output_tokens × 0.0513 × 1.2
# Used when TOPAS_H_AGE_INIT=0
_OLDMETA_AGENT_D_R = {
    ("Alice", 0): 51.3743,
    ("Bob", 1): 47.5736,
    ("Eve", 2): 36.7875,
    ("Alex", 3): 23.5062,
    ("Edward", 4): 58.5453,
}
# Max empirical samples kept per (agent, stage) for the conditional expectation
STAGE_SAMPLE_CAP = int(os.environ.get("TOPAS_STAGE_SAMPLE_CAP", "256"))

# Request-level K-neighborhood (Eq. k-neighborhood): at most K preemptions and
# K new admissions per decision step (0 = unbounded)
K_NEIGHBORHOOD = int(os.environ.get("TOPAS_K", "0"))

# System parameters (offline profiling)
T_DECODE_PER_TOKEN = float(os.environ.get("TOPAS_T_DECODE", "0.0513"))

# Prefill lookup table: (batch_size, aligned_tokens) -> latency (s)
_PREFILL_LOOKUP = {
    ( 1,   512): 0.1732, ( 1,  1024): 0.3154, ( 1,  1536): 0.4488, ( 1,  2048): 0.5943,
    ( 1,  2560): 0.7500, ( 1,  3072): 0.8959, ( 1,  3584): 1.0240, ( 1,  4096): 1.1745,
    ( 1,  4608): 1.3451, ( 1,  5120): 1.4840, ( 1,  5632): 1.6123, ( 1,  6144): 1.7862,
    ( 1,  6656): 1.9122, ( 1,  7168): 2.0888, ( 1,  7680): 2.2655, ( 1,  8192): 2.3710,
    ( 2,   512): 0.2731, ( 2,  1024): 0.4937, ( 2,  1536): 0.6909, ( 2,  2048): 0.9067,
    ( 2,  2560): 1.1443, ( 2,  3072): 1.3649, ( 2,  3584): 1.5509, ( 2,  4096): 1.7813,
    ( 2,  4608): 2.0401, ( 2,  5120): 2.2438, ( 2,  5632): 2.4351, ( 2,  6144): 2.6995,
    ( 2,  6656): 2.8827, ( 2,  7168): 3.1477, ( 2,  7680): 3.4104, ( 2,  8192): 3.5648,
    ( 3,   512): 0.4273, ( 3,  1024): 0.7324, ( 3,  1536): 1.0625, ( 3,  2048): 1.3896,
    ( 3,  2560): 1.7333, ( 3,  3072): 2.0711, ( 3,  3584): 2.3806, ( 3,  4096): 2.7063,
    ( 3,  4608): 3.0749, ( 3,  5120): 3.3083, ( 3,  5632): 3.5335, ( 3,  6144): 3.8202,
    ( 3,  6656): 4.0546, ( 3,  7168): 4.3435, ( 3,  7680): 4.6325, ( 3,  8192): 4.8330,
    ( 4,   512): 0.5461, ( 4,  1024): 1.0037, ( 4,  1536): 1.4540, ( 4,  2048): 1.8985,
    ( 4,  2560): 2.3864, ( 4,  3072): 2.8076, ( 4,  3584): 3.0415, ( 4,  4096): 3.3093,
    ( 4,  4608): 3.9174, ( 4,  5120): 3.4639, ( 4,  5632): 3.7683, ( 4,  6144): 4.0083,
    ( 4,  6656): 4.3124, ( 4,  7168): 4.6167, ( 4,  7680): 4.8232,
    ( 5,   512): 0.6615, ( 5,  1024): 1.2672, ( 5,  1536): 1.8365, ( 5,  2048): 2.4293,
    ( 5,  2560): 2.8279, ( 5,  3072): 3.2712, ( 5,  3584): 3.6207, ( 5,  4096): 3.9966,
    ( 5,  4608): 3.6811, ( 5,  5120): 4.0320, ( 5,  5632): 3.9231, ( 5,  6144): 4.2370,
    ( 5,  6656): 4.4950, ( 5,  7168): 4.8005, ( 5,  7680): 5.1119, ( 5,  8192): 5.3402,
    ( 6,   512): 0.7267, ( 6,  1024): 1.4699, ( 6,  1536): 2.2485, ( 6,  2048): 2.7324,
    ( 6,  2560): 3.1706, ( 6,  3072): 3.8468, ( 6,  3584): 3.3705, ( 6,  4096): 3.7301,
    ( 6,  4608): 3.9273, ( 6,  5120): 4.2683, ( 6,  5632): 3.8110, ( 6,  6144): 4.1260,
    ( 6,  6656): 4.3838, ( 6,  7168): 4.6990, ( 6,  7680): 5.0136, ( 6,  8192): 5.2360,
    ( 7,   512): 0.8791, ( 7,  1024): 1.8000, ( 7,  1536): 2.5965, ( 7,  2048): 2.9776,
    ( 7,  2560): 3.6216, ( 7,  3072): 3.5519, ( 7,  3584): 3.4623, ( 7,  4096): 3.8493,
    ( 7,  4608): 4.2821, ( 7,  5120): 4.6814, ( 7,  5632): 4.0830, ( 7,  6144): 4.4066,
    ( 7,  6656): 4.6745, ( 7,  7168): 4.9910, ( 7,  7680): 5.3104, ( 7,  8192): 5.5507,
    ( 8,   512): 1.0680, ( 8,  1024): 2.0645, ( 8,  1536): 2.7365, ( 8,  2048): 3.3018,
    ( 8,  2560): 3.3652, ( 8,  3072): 3.5516, ( 8,  3584): 3.6632, ( 8,  4096): 4.0120,
    ( 8,  4608): 4.0954, ( 8,  5120): 4.4808, ( 8,  5632): 3.9877, ( 8,  6144): 4.3119,
    ( 8,  6656): 4.5764, ( 8,  7168): 4.8997, ( 8,  7680): 5.2261, ( 8,  8192): 5.4530,
    ( 9,   512): 1.2226, ( 9,  1024): 2.3396, ( 9,  1536): 2.9378, ( 9,  2048): 3.6748,
    ( 9,  2560): 3.3141, ( 9,  3072): 3.7174, ( 9,  3584): 3.9127, ( 9,  4096): 4.3148,
    ( 9,  4608): 4.2067, ( 9,  5120): 4.5857, ( 9,  5632): 4.1773, ( 9,  6144): 4.5062,
    ( 9,  6656): 4.7742, ( 9,  7168): 5.0945, ( 9,  7680): 5.4170, ( 9,  8192): 5.6571,
    (10,   512): 1.3265, (10,  1024): 2.5482, (10,  1536): 3.1908, (10,  2048): 3.4228,
    (10,  2560): 3.4089, (10,  3072): 3.8455, (10,  3584): 3.7279, (10,  4096): 4.1205,
    (10,  4608): 4.4350, (10,  5120): 4.8518, (10,  5632): 4.0915, (10,  6144): 4.4202,
    (10,  6656): 4.6916, (10,  7168): 5.0202, (10,  7680): 5.3493, (10,  8192): 5.5886,
}

# Swap bandwidth params (for C_swap estimation)
KV_BYTES_PER_TOKEN = int(os.environ.get("TOPAS_KV_BYTES_PER_TOKEN", "262144"))
SWAP_BANDWIDTH_GBS = float(os.environ.get("TOPAS_SWAP_BW_GBS", "24.0"))  # GB/s


def _prefix_transfer_cost(
    prefix_len: int,
    kv_bytes_per_token: int = KV_BYTES_PER_TOKEN,
    swap_bandwidth_gbs: float = SWAP_BANDWIDTH_GBS,
) -> float:
    """State-independent time to transfer an agent prefix between CPU and GPU."""
    if prefix_len <= 0 or kv_bytes_per_token <= 0 or swap_bandwidth_gbs <= 0:
        return 0.0
    bandwidth_bytes = swap_bandwidth_gbs * 1e9
    return (prefix_len * kv_bytes_per_token) / bandwidth_bytes


# Budget
NEW_TOKEN_RATIO = float(os.environ.get("TOPAS_NEW_TOKEN_RATIO", "0.5"))
CLIP_MAX_NEW_TOKENS = int(os.environ.get("TOPAS_CLIP_MAX_NEW", "8192"))
# Must match Scheduler._RETRACT_MIN_DECODE_STEPS. A candidate cannot drop an
# agent whose request the executor will refuse to retract.
RETRACT_MIN_DECODE_STEPS = int(
    os.environ.get("SGLANG_OURS_RETRACT_MIN_DECODE_STEPS", "8")
)

# A runtime-owned progress gate. The solver may use a credit only for a
# request that is actually retracted; a non-abort completion refills credits.
# With the default cap of one, there can be at most one actual retraction
# between two real completions.
PREEMPTION_BUDGET = max(0, int(os.environ.get("TOPAS_PREEMPT_BUDGET", "1")))
PREEMPTION_REFILL = max(0, int(os.environ.get("TOPAS_PREEMPT_REFILL", "1")))
# The old implementation's completion-backed gate is not a manuscript search
# bound. Disable this extra bound in task_lp unless explicitly requested; K and
# the executor's young-request protection still apply. Legacy modes retain it.
TASK_LP_PROGRESS_GATE = os.environ.get("TOPAS_TASK_LP_PROGRESS_GATE", "0") == "1"

# No-op caching
NOOP_REUSE_SEC = float(os.environ.get("TOPAS_NOOP_REUSE_SEC", "0.5"))
NOOP_BUDGET_DELTA = int(os.environ.get("TOPAS_NOOP_BUDGET_DELTA", "512"))
FORCE_RESOLVE_SEC = float(os.environ.get("TOPAS_FORCE_RESOLVE_SEC", "1.0"))

# Candidate enumeration cap: enumerate all subsets when pool small, else greedy
ENUM_POOL_LIMIT = int(os.environ.get("TOPAS_ENUM_POOL_LIMIT", "7"))

# Debug logging is opt-in. The old default wrote one line for every solver
# event, which would contaminate scheduler-overhead measurements.
_DEBUG_ENABLED = os.environ.get("TOPAS_DEBUG", "0").strip().lower() in {
    "1", "true", "yes", "on"
}
_DEBUG_LOG_PATH = os.environ.get("TOPAS_DEBUG_LOG", "/tmp/topas_debug.log")
_debug_log_counter = 0
_debug_log_file = None

# Solver timing is opt-in because even two extra clock reads per decision are
# measurable at very high scheduling rates. Experiments should set this to 1.
_OVERHEAD_STATS_ENABLED = os.environ.get("TOPAS_OVERHEAD_STATS", "0").strip().lower() in {
    "1", "true", "yes", "on"
}
_OVERHEAD_SAMPLE_CAP = max(
    0, int(os.environ.get("TOPAS_OVERHEAD_SAMPLE_CAP", "4096"))
)


def _debug_log(msg: str) -> None:
    """Write debug message to log file."""
    global _debug_log_file, _debug_log_counter
    if not _DEBUG_ENABLED:
        return
    try:
        if _debug_log_file is None:
            _debug_log_file = open(_DEBUG_LOG_PATH, 'a', buffering=1)
            _debug_log_file.write(
                f"\n=== Topas Debug Log Started {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n"
                f"reuse={ENABLE_REUSE}, beta={BETA_REUSE}, rho_age={RHO_AGE}, "
                f"H_age_init={H_AGE_INIT}, K={K_NEIGHBORHOOD}\n"
            )
        _debug_log_file.write(f"[{_debug_log_counter}] {msg}\n")
    except Exception:
        pass  # Silent fail


# ============================================================================
# Request metadata extraction
# ============================================================================

def _get_dag_step(req: "Req") -> int:
    """Extract stage index (dag_step) from request metadata."""
    custom_params = getattr(req.sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        raw = custom_params.get("dag_step")
        if raw is not None:
            try:
                return int(raw)
            except (TypeError, ValueError):
                pass
    # Fallback: parse from extra_key like "agent5" → step 5
    extra_key = str(getattr(req, "extra_key", "") or "")
    if extra_key.startswith("agent") and len(extra_key) > len("agent"):
        suffix = extra_key[len("agent"):]
        if suffix.isdigit():
            return int(suffix)
        if len(suffix) == 1 and suffix.isalpha():
            return ord(suffix.upper()) - ord("A") + 1
    return 0


def _get_total_stages(req: "Req") -> int:
    """Extract total stages in this task's workflow."""
    custom_params = getattr(req.sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        raw = custom_params.get("total_stages")
        if raw is not None:
            try:
                return int(raw)
            except (TypeError, ValueError):
                pass
    return 10  # default for unknown workflows


def _get_task_arrival_time(req: "Req") -> float:
    """Extract task-level arrival time."""
    custom_params = getattr(req.sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        raw = custom_params.get("task_arrival_time")
        if raw is not None:
            try:
                return float(raw)
            except (TypeError, ValueError):
                pass
    return getattr(req.time_stats, "wait_queue_entry_time", 0.0)


def _get_task_id(req: "Req") -> str:
    """Extract task identifier (for |tasks(A_in)| in the movement charge)."""
    custom_params = getattr(req.sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        raw = custom_params.get("task_id")
        if raw is not None:
            return str(raw)
    # Fallback: identify task by (arrival_time) which is task-level metadata
    return f"arr:{_get_task_arrival_time(req):.6f}"


def _get_stage_elapsed(req: "Req") -> float:
    """Elapsed service time already spent in this request's stage (ReAct rounds).

    Provided by the orchestrator when available; 0 otherwise (chain3: each
    stage is exactly one request, so 0 is exact).
    """
    custom_params = getattr(req.sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        raw = custom_params.get("stage_elapsed")
        if raw is not None:
            try:
                return max(0.0, float(raw))
            except (TypeError, ValueError):
                pass
    return 0.0


def _get_agent_id(req: "Req") -> str:
    """Return the prefix-cache identity used for residency decisions."""
    return str(getattr(req, "extra_key", "") or "")


def _is_agent_id(aid: str) -> bool:
    return bool(aid)


def _get_workflow_node_id(req: "Req") -> str:
    """Return the DAG-stage identity, falling back to the cache identity.

    The scheduler groups resident prefixes by ``extra_key``. A workflow may
    intentionally use the same prefix at multiple nodes, so predecessor
    lookahead must instead use this stage-level identity.
    """
    custom_params = getattr(req.sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        raw = custom_params.get("workflow_node_id")
        if raw is not None:
            node_id = str(raw).strip()
            if node_id and node_id.lower() != "none":
                return node_id
    return _get_agent_id(req)


def _get_next_agents(req: "Req") -> List[str]:
    """Extract next_agent field from request metadata (DAG successor list).

    Returns list of agent IDs that depend on this request's completion.
    E.g., for a fork point: ["agentB", "agentC"]
    """
    custom_params = getattr(req.sampling_params, "custom_params", None)
    if isinstance(custom_params, dict):
        raw = custom_params.get("next_agent")
        if raw is not None:
            raw_str = str(raw).strip()
            if raw_str and raw_str.lower() != "none":
                # Split comma-separated list: "agentB,agentC" → ["agentB", "agentC"]
                return [a.strip() for a in raw_str.split(",") if a.strip()]
    return []


def _get_workflow_successors(req: "Req") -> List[Tuple[str, Optional[str]]]:
    """Return ``(workflow_node_id, prefix_cache_id)`` successor bindings.

    ``workflow_successors`` is structured metadata emitted by the MetaGPT
    runner. The legacy ``next_agent`` string remains supported for callers
    whose node and prefix-cache identities are already the same.
    """
    custom_params = getattr(req.sampling_params, "custom_params", None)
    if isinstance(custom_params, dict) and "workflow_successors" in custom_params:
        raw_successors = custom_params.get("workflow_successors")
        if not isinstance(raw_successors, list):
            logger.warning(
                "TOPAS workflow_successors must be a list; falling back to "
                "legacy next_agent metadata"
            )
            return [(node_id, None) for node_id in _get_next_agents(req)]

        successors: List[Tuple[str, Optional[str]]] = []
        for raw_successor in raw_successors:
            if not isinstance(raw_successor, dict):
                continue
            raw_node_id = raw_successor.get("node_id")
            if raw_node_id is None:
                continue
            node_id = str(raw_node_id).strip()
            if not node_id or node_id.lower() == "none":
                continue
            raw_agent_id = raw_successor.get("extra_key")
            agent_id = None
            if raw_agent_id is not None:
                normalized_agent_id = str(raw_agent_id).strip()
                if normalized_agent_id and normalized_agent_id.lower() != "none":
                    agent_id = normalized_agent_id
            successors.append((node_id, agent_id))
        return successors

    return [(node_id, None) for node_id in _get_next_agents(req)]


def _get_predecessor_agent(aid: str) -> Optional[str]:
    """Direct predecessor of an agent in the known workflow DAG.

    chain3: agentA -> agentB -> agentC. Generalizes via naming convention;
    orchestrator-provided DAG metadata can override this in the future.

    NOTE: This is a FALLBACK for simple chains. For DAG workflows, use
    _build_dag_topology() to extract actual predecessor relationships from
    next_agent metadata.
    """
    if aid.startswith("agent") and len(aid) > len("agent"):
        suffix = aid[len("agent"):]
        if len(suffix) == 1 and suffix.isalpha() and suffix.upper() > "A":
            return "agent" + chr(ord(suffix.upper()) - 1)
        if suffix.isdigit() and int(suffix) > 1:
            return "agent" + str(int(suffix) - 1)
    return None


# ============================================================================
# DAG topology extraction for direct-predecessor future reuse
# ============================================================================

def _build_dag_topology(
    all_reqs: List["Req"],
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Extract workflow-node topology and its prefix-cache bindings.

    Returns:
        ``(predecessors_by_node, successors_by_node, nodes_by_agent)`` where
        the first two maps use workflow node IDs and ``nodes_by_agent`` maps a
        prefix-cache ``extra_key`` to its DAG nodes.

    For diamond DAG: A→(B,C)→D, this returns:
        predecessors = {"agentB": {"agentA"}, "agentC": {"agentA"}, "agentD": {"agentB", "agentC"}}
        successors = {"agentA": {"agentB", "agentC"}, "agentB": {"agentD"}, "agentC": {"agentD"}}
    """
    successors: Dict[str, Set[str]] = {}
    predecessors: Dict[str, Set[str]] = {}
    node_to_agent: Dict[str, str] = {}

    for req in all_reqs:
        aid = _get_agent_id(req)
        if not _is_agent_id(aid):
            continue
        node_id = _get_workflow_node_id(req)
        if not node_id:
            continue
        node_to_agent[node_id] = aid
        for successor_node_id, successor_aid in _get_workflow_successors(req):
            successors.setdefault(node_id, set()).add(successor_node_id)
            predecessors.setdefault(successor_node_id, set()).add(node_id)
            if successor_aid is not None:
                existing_aid = node_to_agent.get(successor_node_id)
                if existing_aid is not None and existing_aid != successor_aid:
                    logger.warning(
                        "TOPAS workflow metadata maps node %s to both %s and %s; "
                        "keeping the observed request identity",
                        successor_node_id,
                        existing_aid,
                        successor_aid,
                    )
                else:
                    node_to_agent[successor_node_id] = successor_aid

    nodes_by_agent: Dict[str, Set[str]] = {}
    for node_id, aid in node_to_agent.items():
        if aid:
            nodes_by_agent.setdefault(aid, set()).add(node_id)

    return predecessors, successors, nodes_by_agent


def _compute_reuse_demand(
    agent_id: str,
    ready_count: int,
    nodes_by_agent: Dict[str, Set[str]],
    predecessors_by_node: Dict[str, Set[str]],
    running_reqs_by_node: Dict[str, List["Req"]],
    beta: float,
) -> Tuple[float, Set[str]]:
    """Compute future demand without conflating nodes sharing a prefix.

    ``ready_count`` is retained for compatibility with earlier callers but is
    deliberately excluded: current ready work already contributes through
    admission gain and the joint KV constraint. Lookahead is the union of the
    actual predecessor *nodes* of stages sharing this cache identity. Thus
    Alice/ProductManager counts Mike_1 requests only, rather than every request
    with the TeamLeader extra_key.
    """
    del ready_count
    predecessor_nodes: Set[str] = set()
    for node_id in nodes_by_agent.get(agent_id, set()):
        predecessor_nodes.update(predecessors_by_node.get(node_id, set()))

    # Preserve the legacy agentA -> agentB behavior when callers do not carry
    # explicit workflow metadata.
    if not predecessor_nodes:
        fallback_predecessor = _get_predecessor_agent(agent_id)
        if fallback_predecessor:
            predecessor_nodes.add(fallback_predecessor)

    predecessor_running = sum(
        len(running_reqs_by_node.get(node_id, []))
        for node_id in predecessor_nodes
    )
    return beta * predecessor_running, predecessor_nodes


# ============================================================================
# Token cost estimation (unchanged)
# ============================================================================

def _req_token_cost(req: "Req", page_size: int) -> int:
    """Estimate total KV tokens consumed by admitting req."""
    fill_ids = getattr(req, "fill_ids", None)
    prefix_indices = getattr(req, "prefix_indices", None)
    origin = getattr(req, "origin_input_ids", None)

    fill_len = len(fill_ids) if fill_ids is not None else 0
    prefix_len = len(prefix_indices) if prefix_indices is not None else 0
    extend = fill_len - prefix_len if fill_len > prefix_len else 0
    if extend <= 0:
        extend = len(origin) if origin is not None else 0
    paged_extend = -(-extend // page_size) * page_size if page_size > 1 else extend
    max_new = min(
        getattr(req.sampling_params, "max_new_tokens", 0),
        CLIP_MAX_NEW_TOKENS,
    )
    return paged_extend + max_new


def _running_req_future_offset(req: "Req", new_token_ratio: float) -> int:
    """Estimate how many more tokens a running req will generate."""
    remaining = min(
        req.sampling_params.max_new_tokens - len(req.output_ids),
        CLIP_MAX_NEW_TOKENS,
    )
    return int(max(0, remaining) * new_token_ratio)


def _running_req_retract_release(req: "Req", page_size: int,
                                 seq_len: Optional[int] = None) -> int:
    """KV range released by native ScheduleBatch.release_req.

    Serving calls supply the batch's authoritative seq_lens_cpu entry. The
    fallback is solely for lightweight CPU request fixtures without a native
    batch: the latest sampled output token has no KV yet. Never add output_ids
    to fill_ids, which already contains old outputs after a re-admission.
    """
    prefix_len = len(getattr(req, "prefix_indices", ()))
    if seq_len is None:
        seq_len = len(req.origin_input_ids) + max(0, len(req.output_ids) - 1)
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 0:
        raise RuntimeError("TOPAS running KV sequence length must be a nonnegative integer")
    if prefix_len > seq_len:
        raise RuntimeError("TOPAS running matched prefix exceeds its physical KV sequence length")
    if page_size > 1:
        last_uncached_pos = (prefix_len // page_size) * page_size
    else:
        last_uncached_pos = prefix_len
    return max(0, seq_len - last_uncached_pos)


def _running_kv_sequence_lengths(running_batch) -> Dict[int, int]:
    """Freeze native request-indexed physical lengths once per scheduling event.

    Invalid native metadata fails before any transition. A fixture that omits
    seq_lens_cpu entirely may use the explicit fixture fallback above; a batch
    that exposes seq_lens_cpu but supplies None or a mismatched vector may not.
    """
    reqs = list(running_batch.reqs) if running_batch is not None else []
    if len({id(req) for req in reqs}) != len(reqs):
        raise RuntimeError("TOPAS running batch contains duplicate request objects")
    if not reqs:
        return {}
    missing = object()
    lengths = getattr(running_batch, "seq_lens_cpu", missing)
    if lengths is missing:
        if type(running_batch).__module__ == "sglang.srt.managers.schedule_batch":
            raise RuntimeError("TOPAS native running batch lacks seq_lens_cpu")
        return {id(req): len(req.origin_input_ids) + max(0, len(req.output_ids) - 1)
                for req in reqs}
    if lengths is None:
        raise RuntimeError("TOPAS nonempty running batch has no seq_lens_cpu")
    device = getattr(lengths, "device", None)
    if device is not None and str(device) != "cpu":
        raise RuntimeError("TOPAS seq_lens_cpu must reside on CPU")
    try:
        values = lengths.tolist() if hasattr(lengths, "tolist") else list(lengths)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise RuntimeError("TOPAS cannot read running seq_lens_cpu") from exc
    if len(values) != len(reqs):
        raise RuntimeError("TOPAS running request/seq_lens_cpu index counts differ")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
           for value in values):
        raise RuntimeError("TOPAS seq_lens_cpu entries must be nonnegative integers")
    return {id(req): value for req, value in zip(reqs, values)}


def _running_private_retract_releases(running_batch, tree_cache, page_size):
    """Count native request-owned release slots once per event, before search.

    The cache's existing ownership filter excludes tree-owned slots even if a
    request's matched prefix boundary is stale. Static prefix release remains
    accounted separately by get_agent_release_credit; extra cached suffixes
    freed on whole-branch swap-out are conservatively omitted here.
    """
    started = time.perf_counter_ns()
    lengths = _running_kv_sequence_lengths(running_batch)
    reqs = list(running_batch.reqs) if running_batch is not None else []
    fixture = bool(reqs) and not hasattr(running_batch, "seq_lens_cpu")
    releases = {}
    stats = {
        "mode": "lightweight_cpu_fixture" if fixture else "native_seq_lens_and_ownership_filter",
        "running_requests": len(reqs), "ownership_filter_calls": 0,
        "private_release_tokens": 0, "wall_ms": 0.0,
        "per_candidate_recomputations": 0,
        "extra_cached_suffix_release": "conservatively_omitted",
        "ownership_filter_may_gpu_readback_or_synchronize": not fixture,
        "evaluation": "lazy_once_per_request_per_event",
    }
    if fixture:
        releases = {id(req): _running_req_retract_release(req, page_size, lengths[id(req)])
                    for req in reqs}
    elif reqs:
        owner_filter = getattr(tree_cache, "filter_request_owned_indices", None)
        pool = getattr(running_batch, "req_to_token_pool", None)
        slots = getattr(pool, "req_to_token", None)
        if not callable(owner_filter) or slots is None:
            raise RuntimeError("TOPAS native release oracle requires request token pool and cache ownership filter")
        pool_indices = [getattr(req, "req_pool_idx", None) for req in reqs]
        if (any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in pool_indices)
                or len(set(pool_indices)) != len(pool_indices)):
            raise RuntimeError("TOPAS running request pool indices must be distinct nonnegative integers")
        indexed = {id(req): (req, index) for req, index in zip(reqs, pool_indices)}

        class LazyPrivateReleases(dict):
            def __missing__(self, rid):
                req, pool_index = indexed[rid]  # unindexed requests fail
                query_started = time.perf_counter_ns()
                seq_len = lengths[rid]
                count = _running_req_retract_release(req, page_size, seq_len)
                indices = slots[pool_index, seq_len - count:seq_len]
                if indices.numel() != count:
                    raise RuntimeError("TOPAS physical release range exceeds request token pool row")
                # Native filter detaches/copies candidate slots and radix values
                # to CPU. This can synchronize the device; reuse its result.
                private = owner_filter(req, indices)
                stats["ownership_filter_calls"] += 1
                private_count = int(private.numel())
                if private_count < 0 or private_count > count:
                    raise RuntimeError("TOPAS ownership filter returned an invalid private release count")
                self[rid] = private_count
                stats["private_release_tokens"] += private_count
                stats["wall_ms"] += (time.perf_counter_ns() - query_started) / 1e6
                return private_count

        releases = LazyPrivateReleases()
    global _last_physical_kv_oracle_stats
    stats["private_release_tokens"] = sum(releases.values())
    stats["wall_ms"] += (time.perf_counter_ns() - started) / 1e6
    _last_physical_kv_oracle_stats = stats
    return releases


def _decode_redo_cost(req: "Req") -> float:
    """Seconds of generated decode work discarded by preempting ``req``."""
    output_ids = getattr(req, "output_ids", None)
    generated_tokens = len(output_ids) if output_ids is not None else 0
    return generated_tokens * T_DECODE_PER_TOKEN


def _f_prefill(length: int, batch_size: int = 1) -> float:
    """Prefill latency estimate from the profiling lookup table."""
    aligned_tokens = ((length + 511) // 512) * 512
    aligned_tokens = max(512, min(aligned_tokens, 8192))
    batch_size = max(1, min(batch_size, 10))
    key = (batch_size, aligned_tokens)
    if key in _PREFILL_LOOKUP:
        return _PREFILL_LOOKUP[key]
    same_batch = [(t, lat) for (b, t), lat in _PREFILL_LOOKUP.items() if b == batch_size]
    if same_batch:
        same_batch.sort()
        for i, (t, lat) in enumerate(same_batch):
            if t >= aligned_tokens:
                if i == 0:
                    return lat
                t1, lat1 = same_batch[i - 1]
                alpha = (aligned_tokens - t1) / (t - t1)
                return lat1 + alpha * (lat - lat1)
        return same_batch[-1][1]
    return aligned_tokens / 3000.0


# ============================================================================
# Online stage service-time statistics (for Delta_prog and H_age)
# ============================================================================

class StageTimeStats:
    """Per-(agent, stage) online statistics of stage service times.

    Modeling target: S = the task's TOTAL inference time on this stage, i.e.
    the sum of the service times of all its ReAct-round requests (inter-round
    waiting excluded). One empirical distribution per (agent, stage).

    For a request r that is round n of its stage, tau_e = stage_elapsed(r) is
    the summed inference time of rounds 1..n-1, and the arrival of r itself
    tells us S > tau_e. With d_r the expected service time of this round,

        Rhat(tau_e)  = E[S - tau_e | S > tau_e]
        Rhat+        = P(S > tau_e+d_r | S > tau_e) *
                       E[S - tau_e - d_r | S > tau_e + d_r]
        Delta_prog   = Rhat - Rhat+ = E[ min(S - tau_e, d_r) | S > tau_e ]

    i.e. the expected JCT reduction from completing this round: d_r if the
    stage continues afterwards, the true residual if this is the last round.
    Computed from the empirical sample set restricted to S > tau_e.

    Samples: every completed request contributes the cumulative point
    stage_elapsed_at_admission + own service duration. Last-round points equal
    the true S; intermediate points are censored lower bounds of S. Censoring
    only biases Delta_prog when the censored residual is below d_r, so the
    estimate is mildly conservative. Per-round durations d_r are tracked as a
    separate EMA with the model-based prior
        prefill(input_len) + max_new_tokens * T_decode.
    For chain3 (one request per stage, no ReAct, ignore_eos fixed decode
    length) tau_e = 0 and Delta_prog degenerates to the exact known stage
    time given by the prior.
    """

    def __init__(self, ema: float = STAGE_STATS_EMA, sample_cap: int = STAGE_SAMPLE_CAP):
        self._ema = ema
        self._sample_cap = sample_cap
        # (agent_id, dag_step) -> recent cumulative stage-time samples (s)
        self._samples: Dict[Tuple[str, int], deque] = {}
        # (agent_id, dag_step) -> EMA of per-request (per-round) service time (s)
        self._req_dur: Dict[Tuple[str, int], float] = {}
        self._count: Dict[Tuple[str, int], int] = {}
        # H_age: moving average over ALL observed stage times
        self.h_age: float = H_AGE_INIT
        self._h_age_seeded = False
        # rid -> (agent_id, dag_step, first_seen_running_ts, stage_elapsed_at_admission)
        self._inflight: Dict[int, Tuple[str, int, float, float]] = {}

        # If H_AGE_INIT=0, use trace-derived d_r for oldmeta workflow
        if H_AGE_INIT == 0.0 and _OLDMETA_AGENT_D_R:
            self.prefill_from_trace_stats(_OLDMETA_AGENT_D_R)
            logging.getLogger(__name__).info(f"[StageTimeStats] Initialized from oldmeta trace: H_age={self.h_age:.1f}s")

    def prefill_from_trace_stats(self, stats: Dict[Tuple[str, int], float]) -> None:
        """Initialize d_r estimates from trace-derived statistics.

        Args:
            stats: {(agent_id, dag_step): estimated_d_r} where estimated_d_r
                   is typically output_tokens * T_DECODE_PER_TOKEN from trace.
        """
        for key, d_r in stats.items():
            if d_r > 0:
                self._req_dur[key] = d_r
                self._count[key] = 0  # mark as pre-seeded but not observed
        if stats:
            # Use median of provided d_r as H_age init (better than global constant)
            vals = [v for v in stats.values() if v > 0]
            if vals:
                self.h_age = sorted(vals)[len(vals) // 2]
                self._h_age_seeded = True
        logging.getLogger(__name__).info(f"[StageTimeStats] prefilled {len(stats)} (agent,stage) pairs, H_age={self.h_age:.1f}s")


    # ---- prior (model-based, exact for chain3) ----
    @staticmethod
    def _prior_request_time(req: "Req") -> float:
        """Model-based service time of ONE request: prefill + full decode."""
        origin = getattr(req, "origin_input_ids", None)
        fill = getattr(req, "fill_ids", None)
        input_len = len(origin) if origin is not None else (len(fill) if fill is not None else 0)
        max_new = min(
            getattr(req.sampling_params, "max_new_tokens", 0) or 0,
            CLIP_MAX_NEW_TOKENS,
        )
        return _f_prefill(max(input_len, 1)) + max_new * T_DECODE_PER_TOKEN

    # ---- queries ----
    def expected_request_time(self, req: "Req") -> float:
        """d_r: expected service time of this round (EMA, prior before samples)."""
        key = (_get_agent_id(req), _get_dag_step(req))
        if key in self._req_dur:
            return self._req_dur[key]
        return self._prior_request_time(req)

    def delta_prog(self, req: "Req") -> float:
        """Delta_prog(r,t) = E[ min(S - tau_e, d_r) | S > tau_e ].

        Empirical conditional expectation over stored samples with S > tau_e.
        With no informative samples (cold start, or tau_e beyond every
        observed S), fall back to d_r: the round is then expected to be the
        stage's last, and its own service time is the JCT reduction.
        """
        tau_e = _get_stage_elapsed(req)
        d_r = self.expected_request_time(req)
        key = (_get_agent_id(req), _get_dag_step(req))
        samples = self._samples.get(key)
        if samples:
            tail = [s - tau_e for s in samples if s > tau_e]
            if tail:
                cond = sum(min(x, d_r) for x in tail) / len(tail)
                return max(cond, 1e-3)
        return max(d_r, 1e-3)

    # ---- observation ----
    def record_sample(self, agent_id: str, dag_step: int,
                      cumulative: float, req_duration: float) -> None:
        """Record one completed request: its round duration and the stage's
        cumulative inference time up to and including it."""
        if cumulative <= 0 or req_duration <= 0:
            return
        key = (agent_id, dag_step)
        buf = self._samples.get(key)
        if buf is None:
            buf = deque(maxlen=self._sample_cap)
            self._samples[key] = buf
        buf.append(cumulative)
        if key in self._req_dur:
            self._req_dur[key] = (1 - self._ema) * self._req_dur[key] + self._ema * req_duration
        else:
            self._req_dur[key] = req_duration
        self._count[key] = self._count.get(key, 0) + 1
        # H_age moving average over observed stage times
        if not self._h_age_seeded:
            self.h_age = cumulative
            self._h_age_seeded = True
        else:
            self.h_age = (1 - self._ema) * self.h_age + self._ema * cumulative

    def observe_running(
        self,
        running_reqs: List["Req"],
        preempted_agents: Set[str],
        now: float,
        waiting_reqs: Optional[List["Req"]] = None,
        preempted_request_ids: Optional[Set[int]] = None,
    ) -> None:
        """Detect request completions by diffing the running set across calls.

        A request that was running and is no longer running (and whose agent
        was not preempted by our last decision) has completed. Its wall-clock
        residency in the running batch is its service time d; the stage's
        cumulative sample is stage_elapsed at admission plus d.
        """
        current: Dict[int, "Req"] = {id(r): r for r in running_reqs}
        waiting_ids = {id(r) for r in (waiting_reqs or [])}
        actual_preempted_ids = set(preempted_request_ids or ())

        # The runtime may retract and re-admit the same Python request before
        # the next solver invocation. Remove its old attempt explicitly so it
        # is neither mistaken for a completion nor allowed to retain its old
        # service-time start timestamp.
        for rid in actual_preempted_ids:
            self._inflight.pop(rid, None)
        # completions
        gone = [rid for rid in self._inflight if rid not in current]
        for rid in gone:
            aid, step, start, elapsed0 = self._inflight.pop(rid)
            # Request-level executor records take precedence. The agent-level
            # fallback is retained only for legacy callers that cannot supply
            # an exact retraction identity.
            if rid in waiting_ids or rid in actual_preempted_ids or (
                not actual_preempted_ids and aid in preempted_agents
            ):
                continue  # preempted, not completed — not a valid sample
            dur = now - start
            self.record_sample(aid, step, elapsed0 + dur, dur)
        # new arrivals into running
        for rid, req in current.items():
            if rid not in self._inflight:
                aid = _get_agent_id(req)
                if _is_agent_id(aid):
                    self._inflight[rid] = (
                        aid, _get_dag_step(req), now, _get_stage_elapsed(req)
                    )
        # safety cap
        if len(self._inflight) > 4096:
            self._inflight.clear()


_stage_stats = StageTimeStats()
_task_tracker = TaskProgressTracker(
    exact_limit=int(os.environ.get("TOPAS_LP_EXACT_LIMIT", "4096")),
    mc_samples=int(os.environ.get("TOPAS_LP_MC_SAMPLES", "512")),
    seed=int(os.environ.get("TOPAS_LP_SEED", "0")),
    default_aging_scale=max(H_AGE_INIT, 1e-3),
    aging_alpha=STAGE_STATS_EMA,
)
_pending_task_plan = None


def _is_task_cache_warmup(req):
    params = getattr(req.sampling_params, "custom_params", None)
    return isinstance(params, dict) and params.get("topas_cache_warmup") is True


def record_topas_admissions(reqs, now=None):
    """Freeze conditional credits for the allocation actually admitted.

    The executor calls this after PrefillAdder accepts the new batch. Requests
    rejected by the executor cannot earn credit. If it accepts a strict subset,
    recompute that subset in selected order against the frozen event snapshot.
    """
    if ADMISSION_MODE != "task_lp":
        return
    now = time.time() if now is None else now
    actual = {id(req): req for req in reqs if _is_agent_id(_get_agent_id(req))}
    # Prefill chunks of an already admitted attempt retain their original
    # credit. Retraction explicitly removes this attribute in the executor.
    actual = {rid: req for rid, req in actual.items()
              if not _is_task_cache_warmup(req) and
              getattr(req, "_topas_task_credit", None) is None}
    if not actual:
        return
    if _pending_task_plan is None:
        raise RuntimeError("task_lp admission has no frozen candidate plan")
    context, ordered, weights = _pending_task_plan
    planned = {id(req) for req in ordered}
    if not set(actual) <= planned:
        raise RuntimeError("executor admitted an unselected task_lp request")
    hypothetical = []
    for req in ordered:
        if id(req) not in actual:
            continue
        credit = weights[id(req)] * context.marginal(req, hypothetical)
        req._topas_task_credit = (max(0.0, credit), now)
        hypothetical.append(req)


def record_topas_request_completion(req, service_seconds):
    """Runtime hook: successful request LLM service, excluding queue/tool waits."""
    if (ADMISSION_MODE == "task_lp" and _is_agent_id(_get_agent_id(req))
            and not _is_task_cache_warmup(req)):
        _task_tracker.complete_request(req, service_seconds, successful=True)


def record_topas_stage_completion(task_id, node_id):
    """Orchestrator event for a ReAct stage known to have finished."""
    if ADMISSION_MODE == "task_lp":
        return _task_tracker.complete_stage(task_id, node_id)
    return False


def _confirmed_task_credit(req):
    if _is_task_cache_warmup(req):
        return 0.0
    value = getattr(req, "_topas_task_credit", None)
    if value is None:
        raise RuntimeError("running task_lp request lacks executor-confirmed credit")
    return float(value[0])



@dataclass
class _AdmissionCredit:
    req: Any
    agent_id: str
    value: float
    admitted_at: float


class AdmissionCreditLedger:
    """Track one frozen admission-value credit per running attempt."""

    def __init__(self) -> None:
        self._entries: Dict[int, _AdmissionCredit] = {}

    def reset(self) -> None:
        self._entries.clear()

    def reconcile(
        self,
        running_reqs: List["Req"],
        waiting_reqs: List["Req"],
        preempted_agents: Set[str],
        now: float,
        credit_fn: Callable[["Req"], float],
        preempted_request_ids: Optional[Set[int]] = None,
    ) -> None:
        """Settle departed attempts and credit requests actually running now.

        A departed request found in the waiting queue was retracted, while a
        departed request absent from that queue completed. Both cases remove
        the old attempt's credit. A later re-admission creates a new frozen
        credit when the request appears in ``running_reqs`` again.
        """
        current = {id(req): req for req in running_reqs}
        waiting_ids = {id(req) for req in waiting_reqs}
        actual_preempted_ids = set(preempted_request_ids or ())

        for rid in list(self._entries):
            entry = self._entries[rid]
            if rid in actual_preempted_ids:
                self._entries.pop(rid)
                _debug_log(
                    f"  Credit revoke: agent={entry.agent_id}, "
                    f"lambda={entry.value:.4f} (runtime-confirmed)"
                )
                continue
            current_req = current.get(rid)
            if current_req is entry.req:
                continue
            self._entries.pop(rid)
            event = (
                "revoke"
                if rid in waiting_ids
                or rid in actual_preempted_ids
                or (not actual_preempted_ids and entry.agent_id in preempted_agents)
                else "settle"
            )
            _debug_log(
                f"  Credit {event}: agent={entry.agent_id}, "
                f"lambda={entry.value:.4f}"
            )

        for rid, req in current.items():
            entry = self._entries.get(rid)
            if entry is not None and entry.req is req:
                continue
            value = max(0.0, float(credit_fn(req)))
            aid = _get_agent_id(req)
            self._entries[rid] = _AdmissionCredit(req, aid, value, now)
            _debug_log(f"  Credit admit: agent={aid}, lambda={value:.4f}")

        if len(self._entries) > 4096:
            raise RuntimeError("TOPAS admission-credit ledger exceeded safety cap")

    def credit_for(self, req: "Req") -> float:
        entry = self._entries.get(id(req))
        if entry is None or entry.req is not req:
            return 0.0
        return entry.value


_admission_credit_ledger = AdmissionCreditLedger()


# ============================================================================
# Aging weight g_i(t)  (Sec 4.4, decoupled: RHO_AGE=0 disables)
# ============================================================================

def aging_weight(req: "Req", now: float) -> float:
    """g_i(t) = 1 + rho * log(1 + (t - a_i) / H_age)."""
    if RHO_AGE <= 0:
        return 1.0
    arrival = _get_task_arrival_time(req)
    age = max(0.0, now - arrival)
    h = max(_task_tracker.aging_scale(default=H_AGE_INIT)
            if ADMISSION_MODE == "task_lp" else _stage_stats.h_age, 1e-3)
    return 1.0 + RHO_AGE * math.log1p(age / h)


def _admission_quantum(reqs: List["Req"]) -> float:
    """Return the common service scale used by Smith-style admission values."""
    if SERVICE_QUANTUM_SEC > 0:
        return max(SERVICE_QUANTUM_SEC, 1e-3)

    durations = sorted(
        _stage_stats.expected_request_time(req)
        for req in reqs
        if _is_agent_id(_get_agent_id(req))
    )
    if durations:
        middle = len(durations) // 2
        if len(durations) % 2:
            return max(durations[middle], 1e-3)
        return max(0.5 * (durations[middle - 1] + durations[middle]), 1e-3)
    return max(_stage_stats.h_age, 1e-3)


def _admission_gain(req: "Req", now: float, quantum: float) -> float:
    """Return the frozen value charged at admission and revoked at preemption.

    ``delta`` is retained for reproducing the earlier formulation. ``smith``
    uses the weighted-completion-rate surrogate ``g*q^2/E[T_r]``. At cold
    start ``Delta_prog`` is approximately ``E[T_r]``; using it directly would
    rank longest requests first, which is the opposite of the Smith/SPT order
    for mean flow time.
    """
    if ADMISSION_MODE == "task_lp":
        raise RuntimeError("task_lp values require a candidate's conditional context")
    age = aging_weight(req, now)
    if ADMISSION_MODE == "delta":
        return age * _stage_stats.delta_prog(req)
    expected = max(_stage_stats.expected_request_time(req), 1e-3)
    return age * max(quantum, 1e-3) ** 2 / expected


def _get_preemption_budget(tree_cache: "BasePrefixCache") -> int:
    """Read or initialize the runtime-owned progress-gate credit balance."""
    raw_budget = getattr(tree_cache, "_topas_preemption_budget", None)
    if raw_budget is None:
        budget = PREEMPTION_BUDGET
        tree_cache._topas_preemption_budget = budget
    else:
        try:
            budget = int(raw_budget)
        except (TypeError, ValueError):
            budget = PREEMPTION_BUDGET
        budget = min(PREEMPTION_BUDGET, max(0, budget))
        tree_cache._topas_preemption_budget = budget

    # The executor reads these attributes so it uses exactly the same settings
    # even when a completion happens before the next solver invocation.
    tree_cache._topas_preemption_budget_cap = PREEMPTION_BUDGET
    tree_cache._topas_preemption_refill = PREEMPTION_REFILL
    return budget


def _consume_actual_preemptions(
    tree_cache: "BasePrefixCache",
) -> Tuple[Set[str], Set[int]]:
    """Consume executor-confirmed retractions since the previous solve."""
    raw_agents = getattr(tree_cache, "_topas_actual_preempted_agents", set())
    raw_request_ids = getattr(tree_cache, "_topas_actual_preempted_request_ids", set())
    agents = {str(agent) for agent in raw_agents if str(agent)}
    request_ids = set()
    for request_id in raw_request_ids:
        try:
            request_ids.add(int(request_id))
        except (TypeError, ValueError):
            continue
    tree_cache._topas_actual_preempted_agents = set()
    tree_cache._topas_actual_preempted_request_ids = set()
    return agents, request_ids


# ============================================================================
# Decision output dataclass (interface unchanged)
# ============================================================================

@dataclass
class TopasDecision:
    """Output of scheduler, consumed by SGLang via tree_cache._ours_decision."""
    selected_agents: List[str] = field(default_factory=list)
    ordered_reqs: List[Any] = field(default_factory=list)
    agents_to_preempt: Set[str] = field(default_factory=set)
    b_by_agent: Dict[str, int] = field(default_factory=dict)
    admit_limit: int = field(default=0)
    best_utility: float = field(default=0.0)
    served_value: float = field(default=0.0)     # J_admit
    reuse_dividend: float = field(default=0.0)   # V_reuse added to Score
    churn_cost: float = field(default=0.0)       # J_move + J_redo + J_revoke
    movement_cost: float = field(default=0.0)
    redo_cost: float = field(default=0.0)
    revoke_cost: float = field(default=0.0)
    effective_budget: int = field(default=0)
    preemption_budget: int = field(default=0)
    service_quantum: float = field(default=0.0)
    admission_mode: str = field(default=ADMISSION_MODE)
    greedy_iterations: int = field(default=0)
    reused: bool = field(default=False)


class TopasOverheadStats:
    """Low-overhead in-process statistics for the TOPAS solver hook."""

    def __init__(self, sample_cap: int = _OVERHEAD_SAMPLE_CAP):
        self.sample_cap = max(0, int(sample_cap))
        self.reset()

    def reset(self) -> None:
        self.decision_count = 0
        self.reused_count = 0
        self.total_wall_ns = 0
        self.total_cpu_ns = 0
        self.max_wall_ns = 0
        self.candidate_evaluations_total = 0
        self.waiting_requests_total = 0
        self.running_requests_total = 0
        self.wall_samples_ns: List[int] = []

    def record(
        self,
        *,
        wall_ns: int,
        cpu_ns: int,
        decision: TopasDecision,
        waiting_requests: int,
        running_requests: int,
    ) -> None:
        wall_ns = max(0, int(wall_ns))
        cpu_ns = max(0, int(cpu_ns))
        self.decision_count += 1
        self.reused_count += int(bool(decision.reused))
        self.total_wall_ns += wall_ns
        self.total_cpu_ns += cpu_ns
        self.max_wall_ns = max(self.max_wall_ns, wall_ns)
        self.candidate_evaluations_total += max(0, int(decision.greedy_iterations))
        self.waiting_requests_total += max(0, int(waiting_requests))
        self.running_requests_total += max(0, int(running_requests))
        if len(self.wall_samples_ns) < self.sample_cap:
            self.wall_samples_ns.append(wall_ns)

    @staticmethod
    def _percentile(values: List[int], fraction: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction)))
        return ordered[index] / 1_000_000.0

    def snapshot(self) -> Dict[str, Any]:
        count = self.decision_count
        return {
            "enabled": _OVERHEAD_STATS_ENABLED,
            "sample_cap": self.sample_cap,
            "sample_count": len(self.wall_samples_ns),
            "decision_count": count,
            "reused_count": self.reused_count,
            "reused_ratio": self.reused_count / count if count else 0.0,
            "total_wall_ms": self.total_wall_ns / 1_000_000.0,
            "total_cpu_ms": self.total_cpu_ns / 1_000_000.0,
            "mean_wall_ms": (
                self.total_wall_ns / count / 1_000_000.0 if count else 0.0
            ),
            "mean_cpu_ms": (
                self.total_cpu_ns / count / 1_000_000.0 if count else 0.0
            ),
            "p50_wall_ms": self._percentile(self.wall_samples_ns, 0.50),
            "p95_wall_ms": self._percentile(self.wall_samples_ns, 0.95),
            "p99_wall_ms": self._percentile(self.wall_samples_ns, 0.99),
            "max_wall_ms": self.max_wall_ns / 1_000_000.0,
            "candidate_evaluations_total": self.candidate_evaluations_total,
            "mean_candidate_evaluations": (
                self.candidate_evaluations_total / count if count else 0.0
            ),
            "mean_waiting_requests": (
                self.waiting_requests_total / count if count else 0.0
            ),
            "mean_running_requests": (
                self.running_requests_total / count if count else 0.0
            ),
        }


@dataclass
class _CandidateEvaluation:
    score: float = -float("inf")
    admitted: List[Any] = field(default_factory=list)
    progress: float = 0.0
    movement_cost: float = 0.0
    redo_cost: float = 0.0
    revoke_cost: float = 0.0
    reuse_value: float = 0.0
    credits: List[float] = field(default_factory=list)

    @property
    def base_cost(self) -> float:
        return self.movement_cost + self.redo_cost + self.revoke_cost


@dataclass
class _SolverSnapshot:
    """Lightweight state signature for no-op caching."""
    waiting_sig: Tuple[Tuple[str, int], ...]
    running_sig: Tuple[Tuple[str, int], ...]
    current_active: Tuple[str, ...]
    token_budget: int
    new_token_ratio: float
    timestamp: float


def _build_snapshot(
    waiting_queue: List["Req"],
    running_batch: Optional["ScheduleBatch"],
    tree_cache: "BasePrefixCache",
    token_budget: Optional[int],
    new_token_ratio: float,
    now: float,
) -> _SolverSnapshot:
    waiting_sig = tuple(
        sorted((_get_agent_id(req), hash(req)) for req in waiting_queue)
    )
    running_items = []
    if running_batch is not None and not running_batch.is_empty():
        for req in running_batch.reqs:
            running_items.append((_get_agent_id(req), hash(req)))
    running_sig = tuple(sorted(running_items))
    current_active = tuple(sorted(getattr(tree_cache, "_active_agents", set())))
    return _SolverSnapshot(
        waiting_sig=waiting_sig,
        running_sig=running_sig,
        current_active=current_active,
        token_budget=int(token_budget or 0),
        new_token_ratio=float(new_token_ratio),
        timestamp=now,
    )


def _can_reuse_noop(
    prev_decision: Optional[TopasDecision],
    prev_snapshot: Optional[_SolverSnapshot],
    curr_snapshot: _SolverSnapshot,
    now: float,
) -> bool:
    if prev_decision is None or prev_snapshot is None:
        return False
    if prev_decision.admit_limit != 0 or prev_decision.agents_to_preempt:
        return False
    if now - prev_snapshot.timestamp > NOOP_REUSE_SEC:
        return False
    if (
        curr_snapshot.waiting_sig != prev_snapshot.waiting_sig
        or curr_snapshot.running_sig != prev_snapshot.running_sig
        or curr_snapshot.current_active != prev_snapshot.current_active
    ):
        return False
    if abs(curr_snapshot.token_budget - prev_snapshot.token_budget) > NOOP_BUDGET_DELTA:
        return False
    if abs(curr_snapshot.new_token_ratio - prev_snapshot.new_token_ratio) > 1e-6:
        return False
    return True


# ============================================================================
# Core scheduler: JCT transition utility over candidate joint states
# ============================================================================

def schedule_topas(
    waiting_queue: List["Req"],
    running_batch: Optional["ScheduleBatch"],
    tree_cache: "BasePrefixCache",
    token_budget: Optional[int],
    page_size: int = 16,
    new_token_ratio: Optional[float] = None,
    now: Optional[float] = None,
    prev_decision: Optional[TopasDecision] = None,
    prev_snapshot: Optional[_SolverSnapshot] = None,
) -> Tuple[TopasDecision, _SolverSnapshot]:
    """
    Decision step (Sec 4.5):
    1. Estimate Delta_prog(r,t), C_swap(a), g_i(t).
    2. Reconcile frozen credits against actual running/waiting requests.
    3. Generate candidate resident sets (K-neighborhood / bounded enumeration).
    4. Compute U_base + optional V_reuse for every feasible joint state.
    5. Pick argmax Score; protect R*, preempt Q_t\\Q*, admit Q*\\Q_t.
    """
    if now is None:
        now = time.time()

    live_new_token_ratio = min(
        1.0,
        max(0.0, NEW_TOKEN_RATIO if new_token_ratio is None else new_token_ratio),
    )
    curr_snapshot = _build_snapshot(
        waiting_queue,
        running_batch,
        tree_cache,
        token_budget,
        live_new_token_ratio,
        now,
    )

    # Update stage-time statistics from observed running-set transitions
    running_reqs_all = (
        list(running_batch.reqs)
        if running_batch is not None and not running_batch.is_empty()
        else []
    )
    running_private_releases = _running_private_retract_releases(running_batch, tree_cache, page_size)

    def physical_retract_release(req):
        # One physical oracle is shared by legacy, full/restricted task-LP,
        # and request-first evaluation. An unindexed request is an error.
        return running_private_releases[id(req)]

    preemption_budget = _get_preemption_budget(tree_cache)
    actual_preempted_agents, actual_preempted_request_ids = _consume_actual_preemptions(
        tree_cache
    )
    task_context = None
    if ADMISSION_MODE == "task_lp":
        task_requests = [r for r in list(waiting_queue) + running_reqs_all
                         if _is_agent_id(_get_agent_id(r))]
        warm = [r for r in task_requests if _is_task_cache_warmup(r)]
        if warm and len(warm) != len(task_requests):
            raise RuntimeError("cache preparation cannot overlap measured task requests")
        for req in task_requests:
            if _is_task_cache_warmup(req):
                continue
            _task_tracker.observe_request(req)
    else:
        _stage_stats.observe_running(
        running_reqs_all,
        actual_preempted_agents,
        now,
        waiting_reqs=waiting_queue,
        preempted_request_ids=actual_preempted_request_ids,
    )
    service_quantum = _admission_quantum(list(waiting_queue) + running_reqs_all)
    _admission_credit_ledger.reconcile(
        running_reqs_all,
        waiting_queue,
        actual_preempted_agents,
        now,
        credit_fn=(lambda req: _confirmed_task_credit(req)) if ADMISSION_MODE == "task_lp"
        else (lambda req: _admission_gain(req, now, service_quantum)),
        preempted_request_ids=actual_preempted_request_ids,
    )

    # Timer: forced re-solve (starvation guard during long decodes)
    force_resolve = bool(
        prev_snapshot and (now - prev_snapshot.timestamp > FORCE_RESOLVE_SEC)
    )

    if not force_resolve and _can_reuse_noop(prev_decision, prev_snapshot, curr_snapshot, now):
        decision = TopasDecision(
            selected_agents=prev_decision.selected_agents[:],
            ordered_reqs=[],
            agents_to_preempt=set(),
            admit_limit=0,
            best_utility=prev_decision.best_utility,
            preemption_budget=preemption_budget,
            service_quantum=service_quantum,
            reused=True,
        )
        return decision, curr_snapshot

    B = int(token_budget or 0)
    if B <= 0:
        retained_agents = sorted(
            {
                _get_agent_id(req)
                for req in running_reqs_all
                if _is_agent_id(_get_agent_id(req))
            }
        )
        return TopasDecision(
            selected_agents=retained_agents,
            effective_budget=B,
            preemption_budget=preemption_budget,
            service_quantum=service_quantum,
        ), curr_snapshot

    if ADMISSION_MODE == "task_lp":
        task_context = _task_tracker.snapshot([r for r in task_requests if not _is_task_cache_warmup(r)])

    global _debug_log_counter
    _debug_log_counter += 1
    _debug_log(
        f"=== Solve #{_debug_log_counter}: B={B}, waiting={len(waiting_queue)}, "
        f"running={len(running_reqs_all)}, H_age={_stage_stats.h_age:.2f}, "
        f"admit_mode={ADMISSION_MODE}, q={service_quantum:.3f}, "
        f"preempt_budget={preemption_budget}"
    )

    # ---- Step 0: partition requests -------------------------------------
    agent_ready_reqs: Dict[str, List[Tuple[float, "Req"]]] = {}
    non_agent_reqs: List["Req"] = []

    for req in waiting_queue:
        aid = _get_agent_id(req)
        if not _is_agent_id(aid):
            non_agent_reqs.append(req)
            continue
        gain = (0.0 if ADMISSION_MODE == "task_lp"
                else _admission_gain(req, now, service_quantum))
        agent_ready_reqs.setdefault(aid, []).append((gain, req))

    agent_running_reqs: Dict[str, List["Req"]] = {}
    running_reqs_by_node: Dict[str, List["Req"]] = {}
    agent_prefix_len: Dict[str, int] = {}

    sys_len_map = getattr(tree_cache, "_agent_sys_prompt_len", {})
    for aid in agent_ready_reqs.keys():
        agent_prefix_len[aid] = int(sys_len_map.get(aid, 0))

    for req in running_reqs_all:
        aid = _get_agent_id(req)
        if not _is_agent_id(aid):
            continue
        agent_running_reqs.setdefault(aid, []).append(req)
        workflow_node_id = _get_workflow_node_id(req)
        if workflow_node_id:
            running_reqs_by_node.setdefault(workflow_node_id, []).append(req)
        if aid not in agent_prefix_len:
            agent_prefix_len[aid] = int(sys_len_map.get(aid, 0))

    for aid in agent_ready_reqs:
        agent_ready_reqs[aid].sort(key=lambda x: -x[0])

    all_agents = set(agent_ready_reqs.keys()) | set(agent_running_reqs.keys())
    if not all_agents:
        ordered_non_agent = sorted(non_agent_reqs, key=lambda r: getattr(r, "arrival_time", 0))
        return TopasDecision(
            selected_agents=[],
            b_by_agent={"": len(ordered_non_agent)} if ordered_non_agent else {},
            ordered_reqs=ordered_non_agent,
            agents_to_preempt=set(),
            admit_limit=len(ordered_non_agent),
            best_utility=0.0,
            effective_budget=B,
            preemption_budget=preemption_budget,
            service_quantum=service_quantum,
            reused=False,
        ), curr_snapshot

    current_active = set(getattr(tree_cache, "_active_agents", set()))
    # Register prefix lengths for all currently resident agents too, so that
    # swap-out costs of idle resident prefixes are estimated correctly.
    for aid in current_active:
        if aid not in agent_prefix_len:
            agent_prefix_len[aid] = int(sys_len_map.get(aid, 0))
    incumbent = set(
        a for a in all_agents if agent_running_reqs.get(a) and a in current_active
    )

    activation_cost_fn = getattr(tree_cache, "get_agent_activation_cost", None)
    activation_credit_fn = getattr(
        tree_cache, "get_agent_activation_request_credit", None
    )
    release_credit_fn = getattr(tree_cache, "get_agent_release_credit", None)

    def activation_cost(aid: str) -> int:
        if callable(activation_cost_fn):
            return max(0, int(activation_cost_fn(aid)))
        return max(0, int(agent_prefix_len.get(aid, 0)))

    def release_credit(aid: str) -> int:
        if callable(release_credit_fn):
            return max(0, int(release_credit_fn(aid)))
        return max(0, int(agent_prefix_len.get(aid, 0)))

    def activation_request_credit(aid: str) -> int:
        if callable(activation_credit_fn):
            return max(0, int(activation_credit_fn(aid)))
        # Generic prefix caches do not distinguish CPU-swap from a hot cache.
        return 0

    def can_retract(req: "Req") -> bool:
        return len(getattr(req, "output_ids", [])) >= RETRACT_MIN_DECODE_STEPS

    def C_swap(aid: str) -> float:
        return _prefix_transfer_cost(agent_prefix_len.get(aid, 0))

    # ---- Step 1: Build DAG topology from metadata -------------------------
    # Extract actual predecessor/successor relationships from next_agent fields
    all_reqs = list(waiting_queue) + running_reqs_all
    predecessors_map, successors_map, nodes_by_agent = _build_dag_topology(all_reqs)

    if predecessors_map or successors_map:
        _debug_log(
            f"  DAG topology: preds={dict(predecessors_map)}, "
            f"succs={dict(successors_map)}, nodes_by_agent={dict(nodes_by_agent)}"
        )

    # ---- Step 2: short-horizon future reuse value -------------------------
    # D_future(a,t) = beta * sum_{p in pred(a)} |Run_p|
    # V_reuse(S'|S_t) = sum_{a in R'} D_future(a,t) * C_swap(a)
    # Current ready work is intentionally absent: its sharing benefit is
    # already represented by admission gain under the joint KV constraint.
    future_reuse_value: Dict[str, float] = {}
    if ENABLE_REUSE:
        for aid in all_agents:
            demand, predecessor_nodes = _compute_reuse_demand(
                aid,
                len(agent_ready_reqs.get(aid, [])),
                nodes_by_agent,
                predecessors_map,
                running_reqs_by_node,
                BETA_REUSE,
            )

            future_reuse_value[aid] = demand * C_swap(aid)
            if future_reuse_value[aid] > 0:
                _debug_log(
                    f"  V_reuse[{aid}] = {future_reuse_value[aid]:.4f} "
                    f"(demand={demand:.1f}, pred_nodes={sorted(predecessor_nodes)})"
                )

    if ADMISSION_MODE == "task_lp":
        future_reuse_value = {
            aid: BETA_REUSE * count * C_swap(aid)
            for aid, count in task_context.reuse_counts(
                [r for r in running_reqs_all if not _is_task_cache_warmup(r)]).items()
        } if ENABLE_REUSE else {}

    # ---- Step 3: utility evaluation of a candidate resident set ----------
    def compute_NewAdmit(R: Set[str]) -> Tuple[List["Req"], float, int]:
        """Budget-constrained fill from R's ready queues, ordered by gain.

        Returns (admitted, sum_of_gains, B_dyn).
        Budget model: B is the currently free+evictable pool.
          - protecting a prefix not yet on GPU consumes budget;
          - dropping an active prefix frees its budget;
          - retracting a preempted agent's running requests frees their
            already-allocated dynamic KV (suffix + generated tokens);
          - running requests of retained agents reserve future decode room.
        K-neighborhood (Eq. k-neighborhood): at most K new admissions per step
        (the preemption side |Q_t \\ Q_{t+1}| <= K is enforced by the caller).
        """
        total_protect = sum(activation_cost(a) for a in R if a not in current_active)
        total_release = sum(release_credit(a) for a in current_active if a not in R)

        # Dynamic KV freed by retracting running requests of preempted agents
        retract_release = 0
        for aid, reqs in agent_running_reqs.items():
            if aid not in R:
                for req in reqs:
                    retract_release += physical_retract_release(req)

        B_dyn = max(0, B + total_release + retract_release - total_protect)

        running_cost = 0
        for aid in R:
            for req in agent_running_reqs.get(aid, []):
                running_cost += _running_req_future_offset(req, live_new_token_ratio)
        available = max(0, B_dyn - running_cost)

        candidates = []
        for aid in R:
            for gain, req in agent_ready_reqs.get(aid, []):
                cost = _req_token_cost(req, page_size)
                # A CPU-swap activation materializes the exact system prefix
                # before admission. Its bytes belong to the static term above,
                # so remove the same expected hit from per-request dynamic KV.
                if aid not in current_active:
                    cost = max(0, cost - activation_request_credit(aid))
                candidates.append((gain, cost, req))
        candidates.sort(key=lambda x: -x[0])

        admitted, gain_sum, used = [], 0.0, 0
        max_admit = K_NEIGHBORHOOD if K_NEIGHBORHOOD > 0 else len(candidates)
        for gain, cost, req in candidates:
            if len(admitted) >= max_admit:
                break
            # PrefillAdder rejects an exact total-token fit to retain a safety
            # slot for continuous batching, so mirror its strict boundary.
            if used + cost < available:
                admitted.append(req)
                gain_sum += gain
                used += cost
        return admitted, gain_sum, B_dyn

    def preempted_reqs_of(R: Set[str]) -> List["Req"]:
        """Q_t \\ Q_{t+1}: running requests whose agent loses residency."""
        out = []
        for aid, reqs in agent_running_reqs.items():
            if aid not in R:
                out.extend(reqs)
        return out

    def is_feasible(R: Set[str]) -> bool:
        # Memory feasibility of the resident-prefix change itself
        total_protect = sum(activation_cost(a) for a in R if a not in current_active)
        total_release = sum(release_credit(a) for a in current_active if a not in R)
        if B + total_release - total_protect < 0:
            return False
        # Eq. (state-constraints): a running request cannot lose residency.
        # The executor intentionally protects young requests from retract, so
        # these agents must remain in the candidate resident set as well.
        preempted = preempted_reqs_of(R)
        for req in preempted:
            if not can_retract(req):
                return False
        # Completion-backed progress gate. This is intentionally checked on
        # request-level preemption, not resident-prefix swap-out: dropping an
        # idle prefix does not discard execution progress.
        if ((ADMISSION_MODE != "task_lp" or TASK_LP_PROGRESS_GATE)
                and len(preempted) > preemption_budget):
            return False
        # Request-level K bound on the preemption side (Eq. k-neighborhood)
        if K_NEIGHBORHOOD > 0 and len(preempted) > K_NEIGHBORHOOD:
            return False
        return True

    def compute_U(R: Set[str], debug: bool = False) -> _CandidateEvaluation:
        """Evaluate the joint state induced by resident set ``R``.

        U_base = J_admit - J_move - J_redo - J_revoke. Future
        reuse is then added when enabled. A candidate is invalid when it
        contains a prefix with neither a retained running request nor a newly
        admitted request.
        """
        if ADMISSION_MODE == "task_lp":
            if SEARCH_MODE == "request_first":
                raise RuntimeError("request_first cannot fall back to joint GreedyPack")
            evaluations = task_evaluations(R)
            return max(evaluations, key=lambda e: e.score) if evaluations else _CandidateEvaluation()
        admitted, progress_gain, _ = compute_NewAdmit(R)
        return score_allocation(R, admitted, progress_gain, [], debug=debug)

    def score_allocation(R, admitted, progress_gain, credits, debug=False):
        useful_agents = {
            aid for aid in R if agent_running_reqs.get(aid)
        } | {_get_agent_id(req) for req in admitted}
        if useful_agents != R:
            if debug:
                _debug_log(
                    f"    [Score] invalid idle-prefix state R={sorted(R)}, "
                    f"useful={sorted(useful_agents)}"
                )
            return _CandidateEvaluation()

        # Movement time M(R_{t+1}|R_t): both directions of prefix transfer
        r_in = {a for a in R if a not in current_active}
        r_out = {a for a in current_active if a not in R}
        movement = sum(C_swap(a) for a in r_in) + sum(C_swap(a) for a in r_out)

        # A_in: newly admitted requests whose prefix is newly swapped in;
        # they wait for the movement. Charge M once per affected task.
        if movement > 0:
            tasks_ain = {
                _get_task_id(r) for r in admitted if _get_agent_id(r) in r_in
            }
            movement_charge = movement * len(tasks_ain)
        else:
            movement_charge = 0.0

        preempted = preempted_reqs_of(R)
        j_redo = sum(_decode_redo_cost(req) for req in preempted)
        j_revoke = sum(_admission_credit_ledger.credit_for(req) for req in preempted)
        base_cost = movement_charge + j_redo + j_revoke
        base_utility = progress_gain - base_cost
        reuse_value = (
            sum(future_reuse_value.get(aid, 0.0) for aid in R)
            if ENABLE_REUSE
            else 0.0
        )
        score = base_utility + reuse_value

        if debug:
            _debug_log(
                f"    [Score] R={sorted(R)}: progress={progress_gain:.3f}, "
                f"M={movement:.3f}, M_charge={movement_charge:.3f}, "
                f"J_redo={j_redo:.3f}, J_revoke={j_revoke:.3f}, "
                f"U_base={base_utility:.3f}, V_reuse={reuse_value:.3f}, "
                f"Score={score:.3f}, admits={len(admitted)}"
            )
        return _CandidateEvaluation(
            score=score,
            admitted=admitted,
            progress=progress_gain,
            movement_cost=movement_charge,
            redo_cost=j_redo,
            revoke_cost=j_revoke,
            reuse_value=reuse_value,
            credits=list(credits),
        )

    def task_evaluations(R):
        if not is_feasible(R):
            return []
        total_protect = sum(activation_cost(a) for a in R if a not in current_active)
        total_release = sum(release_credit(a) for a in current_active if a not in R)
        retract_release = sum(physical_retract_release(r)
                              for r in preempted_reqs_of(R))
        dynamic_budget = B + total_release + retract_release - total_protect
        running_cost = sum(_running_req_future_offset(r, live_new_token_ratio)
                           for aid in R for r in agent_running_reqs.get(aid, []))
        available = dynamic_budget - running_cost
        if available < 0:
            return []

        def cost(req):
            value = _req_token_cost(req, page_size)
            aid = _get_agent_id(req)
            if aid not in current_active:
                value = max(0, value - activation_request_credit(aid))
            return value

        def order(req):
            return (_get_task_arrival_time(req), _get_task_id(req),
                    _get_workflow_node_id(req), str(getattr(req, "rid", "")))

        waiting = [req for aid in sorted(R) for _, req in agent_ready_reqs.get(aid, [])]
        retained = {aid for aid in R if agent_running_reqs.get(aid)}
        return [score_allocation(R, allocation.requests, allocation.progress, allocation.credits)
                for allocation in greedy_pack(
                    R, retained, waiting, available, K_NEIGHBORHOOD,
                    cost, (lambda r, chosen: _stage_stats._prior_request_time(r)
                           if _is_task_cache_warmup(r) else task_context.marginal(r, chosen)),
                    lambda r: aging_weight(r, now),
                    _get_agent_id, _get_task_id, order)]

    def request_first_evaluation():
        # Memory/accounting callbacks are identical to canonical task_evaluations.
        # Only state construction differs; no prefix utilities are enumerated.
        def available(resident):
            total_protect = sum(activation_cost(a) for a in resident if a not in current_active)
            total_release = sum(release_credit(a) for a in current_active if a not in resident)
            retract_release = sum(physical_retract_release(r)
                                  for r in preempted_reqs_of(resident))
            running_cost = sum(_running_req_future_offset(r, live_new_token_ratio)
                               for aid in resident for r in agent_running_reqs.get(aid, []))
            return B + total_release + retract_release - total_protect - running_cost

        def cost(req):
            value = _req_token_cost(req, page_size)
            aid = _get_agent_id(req)
            return (max(0, value - activation_request_credit(aid))
                    if aid not in current_active else value)

        def order(req):
            return (_get_task_arrival_time(req), _get_task_id(req),
                    _get_workflow_node_id(req), str(getattr(req, "rid", "")))

        # Reuse the two exact full-score Evaluation objects after the helper gate.
        # Computing final_eval again would misreport the actual evaluation count.
        scored = {}
        def score_path(resident, admitted, progress, credits):
            evaluation = score_allocation(resident, admitted, progress, credits)
            scored[(frozenset(resident), tuple(id(r) for r in admitted))] = evaluation
            return evaluation.score

        plan = sequential_request_first(
            [req for aid in sorted(agent_ready_reqs) for _, req in agent_ready_reqs[aid]],
            agent_running_reqs, incumbent,
            admission_cap=K_NEIGHBORHOOD, preemption_cap=K_NEIGHBORHOOD,
            cost_fn=cost, available_fn=available, feasible_fn=is_feasible,
            marginal_fn=lambda req, chosen: (_stage_stats._prior_request_time(req)
                if _is_task_cache_warmup(req) else task_context.marginal(req, chosen)),
            age_fn=lambda req: aging_weight(req, now), agent_fn=_get_agent_id,
            task_fn=_get_task_id, order_fn=order, can_retract_fn=can_retract,
            score_fn=score_path)
        global _last_request_first_stats
        _last_request_first_stats = plan.diagnostics
        key = plan.resident, tuple(id(r) for r in plan.admitted)
        return set(plan.resident), scored[key], plan.diagnostics["full_score_evaluations"]

    # ---- Step 4: bounded candidate generation -----------------------------
    # Only agents with ready or running work can enter R'. Future value changes
    # the score among useful states; it never introduces an idle prefix.
    # The K-neighborhood bound of Eq. (k-neighborhood) is request-level and
    # enforced inside compute_NewAdmit (admissions) / is_feasible (preemptions).
    pool = set(a for a in all_agents
               if agent_ready_reqs.get(a) or agent_running_reqs.get(a))

    if ADMISSION_MODE == "task_lp":
        if SEARCH_MODE == "request_first":
            R, final_eval, n_evals = request_first_evaluation()
        else:
            evaluated_states = []

            def evaluate_prefix_set(resident):
                evaluations = task_evaluations(resident)
                for evaluation in evaluations:
                    if math.isfinite(evaluation.score):
                        evaluated_states.append((set(resident), evaluation))
                return max((e.score for e in evaluations), default=-math.inf)

            visited = (restricted_sets(pool, incumbent, evaluate_prefix_set)
                       if SEARCH_MODE == "restricted" else
                       hierarchical_sets(pool, incumbent, ENUM_POOL_LIMIT, evaluate_prefix_set))
            n_evals = len(visited)
            if is_feasible(incumbent):
                evaluated_states.append((set(incumbent), score_allocation(incumbent, [], 0.0, [])))
            feasible = [(resident, evaluation) for resident, evaluation in evaluated_states
                        if math.isfinite(evaluation.score)]
            if any(resident for resident, _ in feasible):
                feasible = [(resident, evaluation) for resident, evaluation in feasible if resident]
            if not feasible:
                R, final_eval = set(incumbent), _CandidateEvaluation()
            else:
                # Prefix iteration and packing order are deterministic; on exact
                # ties prefer a smaller transition, then fewer new admissions.
                R, final_eval = max(feasible, key=lambda item: (
                    item[1].score, -len(item[0].symmetric_difference(incumbent)),
                    -len(item[1].admitted)))
    else:
        candidates_R: List[Set[str]] = []
        n_evals = 0
        if len(pool) <= ENUM_POOL_LIMIT:
            # Full enumeration of feasible subsets (decision dim = #active agents,
            # bounded by workflow structure)
            pool_list = sorted(pool)
            for mask in range(1 << len(pool_list)):
                R = {pool_list[i] for i in range(len(pool_list)) if mask & (1 << i)}
                if not is_feasible(R):
                    continue
                candidates_R.append(R)
        else:
            # Greedy marginal expansion fallback for large pools
            R = set(incumbent)
            candidates_R.append(set(R))
            for _ in range(len(pool)):
                best_a, best_u = None, None
                u_curr = compute_U(R).score
                for a in pool - R:
                    R_try = R | {a}
                    if not is_feasible(R_try):
                        continue
                    u_try = compute_U(R_try).score
                    n_evals += 1
                    if best_u is None or u_try > best_u:
                        best_u, best_a = u_try, a
                if best_a is None or best_u <= u_curr:
                    break
                R = R | {best_a}
                candidates_R.append(set(R))
            # also propose dropping each incumbent (allows preemption moves)
            for a in list(incumbent):
                R_try = R - {a}
                if is_feasible(R_try):
                    candidates_R.append(R_try)
            # and swapping each incumbent for the best outside candidate
            for a in list(incumbent):
                for b in pool - R:
                    R_try = (R - {a}) | {b}
                    if is_feasible(R_try):
                        candidates_R.append(R_try)

        # Always include the incumbent (no-change state) as a candidate
        if is_feasible(incumbent) and not any(R == incumbent for R in candidates_R):
            candidates_R.append(set(incumbent))

        # ---- Step 5: pick argmax Score ---------------------------------------
        best_R: Optional[Set[str]] = None
        best_key: Optional[Tuple[float, float]] = None
        best_eval = _CandidateEvaluation()

        for R in candidates_R:
            evaluation = compute_U(R)
            n_evals += 1
            if not math.isfinite(evaluation.score):
                continue
            # Exact-score ties prefer the smaller transition from the incumbent.
            # This is deterministic and does not smuggle reuse back in as a tie key.
            key = (
                evaluation.score,
                -float(len(R.symmetric_difference(incumbent))),
            )
            if best_key is None or key > best_key:
                best_R, best_key, best_eval = set(R), key, evaluation

        R = best_R if best_R is not None else set(incumbent)
        final_eval = best_eval

    _debug_log(
        f"Chosen R={sorted(R)} (evals={n_evals}), Score={final_eval.score:.3f}, "
        f"J_admit={final_eval.progress:.3f}, "
        f"J_move={final_eval.movement_cost:.3f}, "
        f"J_redo={final_eval.redo_cost:.3f}, "
        f"J_revoke={final_eval.revoke_cost:.3f}, "
        f"V_reuse={final_eval.reuse_value:.3f}, "
        f"admits={len(final_eval.admitted)}"
    )

    # ---- Step 6: fallback and execution delta -----------------------------
    admitted_reqs = final_eval.admitted
    has_running_in_R = any(agent_running_reqs.get(a) for a in R)
    if not admitted_reqs and not has_running_in_R:
        # Pure-loss empty state → fall back to incumbent, cancel preemption
        R = set(incumbent)
        if SEARCH_MODE != "request_first":
            final_eval = compute_U(R)
        # request_first already returned its cached incumbent Evaluation.
        admitted_reqs = final_eval.admitted
        agents_to_preempt: Set[str] = set()
        _debug_log("  FALLBACK to incumbent: 0 admits + 0 running")
    else:
        agents_to_preempt = set(
            a for a in all_agents if a not in R and agent_running_reqs.get(a)
        )

    final_static = sum(agent_prefix_len.get(a, 0) for a in R)
    _debug_log(
        f"Final: R={sorted(R)}, admits={len(admitted_reqs)}, "
        f"preempts={agents_to_preempt}, static={final_static}, "
        f"Score={final_eval.score:.3f}"
    )

    # ---- Step 7: build decision -------------------------------------------
    if ADMISSION_MODE == "task_lp":
        # Keep conditional GreedyPack order. Re-sorting individual frozen
        # gains would destroy the meaning of the candidate's marginals.
        ordered_reqs = list(admitted_reqs)
        global _pending_task_plan
        _pending_task_plan = (task_context, ordered_reqs[:],
                              {id(r): aging_weight(r, now) for r in ordered_reqs})
    else:
        admitted_with_gain = [
            (_admission_gain(r, now, service_quantum), r) for r in admitted_reqs
        ]
        admitted_with_gain.sort(key=lambda x: -x[0])
        ordered_reqs = [r for _, r in admitted_with_gain]

    if non_agent_reqs:
        ordered_non_agent = sorted(non_agent_reqs, key=lambda r: getattr(r, "arrival_time", 0))
        ordered_reqs.extend(ordered_non_agent)

    b_by_agent: Dict[str, int] = {}
    for req in admitted_reqs:
        aid = _get_agent_id(req)
        if _is_agent_id(aid):
            b_by_agent[aid] = b_by_agent.get(aid, 0) + 1
    if non_agent_reqs:
        b_by_agent[""] = len(non_agent_reqs)

    decision = TopasDecision(
        selected_agents=sorted(R),
        ordered_reqs=ordered_reqs,
        agents_to_preempt=agents_to_preempt,
        admit_limit=len(ordered_reqs),
        best_utility=final_eval.score,
        served_value=final_eval.progress,
        reuse_dividend=final_eval.reuse_value,
        churn_cost=final_eval.base_cost,
        movement_cost=final_eval.movement_cost,
        redo_cost=final_eval.redo_cost,
        revoke_cost=final_eval.revoke_cost,
        effective_budget=B,
        preemption_budget=preemption_budget,
        service_quantum=service_quantum,
        admission_mode=ADMISSION_MODE,
        greedy_iterations=n_evals,
        reused=False,
        b_by_agent=b_by_agent,
    )
    return decision, curr_snapshot


# ============================================================================
# SGLang integration hook (unchanged interface)
# ============================================================================

_last_decision: Optional[TopasDecision] = None
_last_snapshot: Optional[_SolverSnapshot] = None
_overhead_stats = TopasOverheadStats()


def get_topas_overhead_stats() -> Dict[str, Any]:
    """Return cumulative solver-hook overhead statistics for this QPS run."""
    stats = _overhead_stats.snapshot()
    stats["physical_kv_release_oracle"] = _last_physical_kv_oracle_stats
    if SEARCH_MODE == "request_first":
        stats["request_first"] = {
            "mode": "request_first", "prefix_candidate_enumerations": 0,
            "last_path": _last_request_first_stats,
        }
    if ADMISSION_MODE == "task_lp":
        stats["reconstructed_task_progress"] = {
            "admission_mode": ADMISSION_MODE,
            "search_mode": SEARCH_MODE,
            "completion_backed_progress_gate_enabled": TASK_LP_PROGRESS_GATE,
            "request_first": _last_request_first_stats,
            "service_profile": _task_tracker.service_profile(),
            "last_context": (_pending_task_plan[0].metadata if _pending_task_plan else None),
        }
    return stats


def reset_topas_state(tree_cache: Optional["BasePrefixCache"] = None) -> None:
    """Reset all scheduler-side state after a successful runtime cache flush.

    TOPAS keeps online service statistics, frozen credits, and a no-op
    snapshot outside the radix cache. A `/flush_cache` boundary must reset
    those values too; otherwise later QPS points inherit earlier workload
    history despite receiving a fresh KV cache.
    """
    global _last_decision, _last_snapshot, _stage_stats, _debug_log_counter, _pending_task_plan, _last_request_first_stats, _last_physical_kv_oracle_stats
    _last_request_first_stats = None
    _last_physical_kv_oracle_stats = None
    _last_decision = None
    _last_snapshot = None
    _admission_credit_ledger.reset()
    _stage_stats = StageTimeStats()
    _task_tracker.reset()
    _pending_task_plan = None
    _debug_log_counter = 0
    _overhead_stats.reset()

    if tree_cache is not None:
        for attr in (
            "_ours_decision",
            "_topas_preemption_budget",
            "_topas_preemption_budget_cap",
            "_topas_preemption_refill",
            "_topas_actual_preempted_agents",
            "_topas_actual_preempted_request_ids",
        ):
            try:
                delattr(tree_cache, attr)
            except AttributeError:
                pass


def run_ours_schedule(
    waiting_queue: List["Req"],
    running_batch: Optional["ScheduleBatch"],
    tree_cache: "BasePrefixCache",
    token_budget: Optional[int],
    page_size: int = 16,
    new_token_ratio: Optional[float] = None,
) -> None:
    """
    Entry point called by SGLang scheduler_base.py for Topas scheduler.
    Writes decision to tree_cache._ours_decision.
    """
    global _last_decision, _last_snapshot

    if _OVERHEAD_STATS_ENABLED:
        wall_start_ns = time.perf_counter_ns()
        cpu_start_ns = time.process_time_ns()

    decision, snapshot = schedule_topas(
        waiting_queue=waiting_queue,
        running_batch=running_batch,
        tree_cache=tree_cache,
        token_budget=token_budget,
        page_size=page_size,
        new_token_ratio=new_token_ratio,
        now=time.time(),
        prev_decision=_last_decision,
        prev_snapshot=_last_snapshot,
    )

    if _OVERHEAD_STATS_ENABLED:
        _overhead_stats.record(
            wall_ns=time.perf_counter_ns() - wall_start_ns,
            cpu_ns=time.process_time_ns() - cpu_start_ns,
            decision=decision,
            waiting_requests=len(waiting_queue),
            running_requests=(
                len(running_batch.reqs)
                if running_batch is not None and not running_batch.is_empty()
                else 0
            ),
        )

    _last_decision = decision
    _last_snapshot = snapshot

    tree_cache._ours_decision = decision


def sort_waiting_queue_by_ours(
    *,
    waiting_queue: List["Req"],
    tree_cache: "BasePrefixCache",
    running_batch: Optional["ScheduleBatch"],
    token_budget: Optional[int],
    new_token_ratio: float,
    page_size: int,
    temporary_deprioritized: set,
) -> None:
    """
    SGLang PrefillAdder entry point (called by schedule_policy.py).
    Runs scheduler, writes decision to tree_cache, and sorts waiting_queue in-place.
    """
    run_ours_schedule(
        waiting_queue=waiting_queue,
        running_batch=running_batch,
        tree_cache=tree_cache,
        token_budget=token_budget,
        new_token_ratio=new_token_ratio,
        page_size=page_size,
    )

    decision = getattr(tree_cache, "_ours_decision", None)
    if decision is None or not decision.ordered_reqs:
        return

    priority_map = {id(req): idx for idx, req in enumerate(decision.ordered_reqs)}

    def sort_key(req):
        if id(req) in priority_map:
            return (0, priority_map[id(req)])
        else:
            return (1, _get_task_arrival_time(req))

    waiting_queue.sort(key=sort_key)
