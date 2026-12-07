"""Request-first sequential construction ablation of manuscript TOPAS.

This is a *physically joint-budget* heuristic, not a claim of no coupling. It
never enumerates prefix candidates or calls joint GreedyPack. Request priorities
drive one construction path. Prefix eviction follows one frozen victim order;
only its final full score and the incumbent score are compared.

Frozen protocol:
* Start with every running agent retained. Whole-agent preemption only.
* Rank running requests once in stable order_fn order. Each uses the same frozen
  task context conditioned on earlier running requests, age * marginal / request
  KV. Rank victim prefixes by (max request density, sum density, agent ID), low
  first. A young/nonretractable request protects its entire prefix.
* Re-rank pending requests by age-weighted marginal after earlier *new* admissions
  divided by request KV. Equal densities prefer an already represented task,
  then stable order_fn. Zero gains remain eligible for fork complementarity.
* Try the selected request and, if necessary, evict prefixes in that fixed order.
  Newly selected prefixes are protected. Rejecting a request rolls back every
  tentative victim removal. Failed requests are not retried within the event.
* A prefix is introduced only with its first request, so no uncovered prefix is
  reserved. Physical budget is strict: sum(new request costs) < available(R).
* Score uses unchanged movement/redo/revoke/reuse callbacks. It is not used to
  compare alternative victim combinations. Accept the final state only when it
  improves the incumbent; with no running work, accept a feasible nonempty state
  under the manuscript's work-conserving rule, including zero-gain requests.

Callers serialize this helper with executor hooks and supply the same immutable
task snapshot, memory functions, aging, K limits, and actual-credit protocol used
by the full policy. Reuse and aging switches remain caller-owned.
"""

from dataclasses import dataclass
import math
from typing import Any, Callable, Iterable, Mapping


@dataclass(frozen=True)
class RequestFirstPlan:
    resident: frozenset[str]
    admitted: tuple[Any, ...]
    preempted: tuple[Any, ...]
    credits: tuple[float, ...]
    progress: float
    dynamic_tokens: int
    score: float
    incumbent_score: float
    accepted: bool
    diagnostics: dict


def _ratio(credit: float, cost: int) -> float:
    return credit / cost if cost else (math.inf if credit > 0 else 0.0)


def sequential_request_first(
    requests: Iterable[Any], running_by_agent: Mapping[str, Iterable[Any]],
    incumbent: Iterable[str], *, admission_cap: int, preemption_cap: int,
    cost_fn: Callable, available_fn: Callable, feasible_fn: Callable,
    marginal_fn: Callable, age_fn: Callable, agent_fn: Callable,
    task_fn: Callable, order_fn: Callable, can_retract_fn: Callable,
    score_fn: Callable,
) -> RequestFirstPlan:
    """Construct one deterministic request-driven state, then apply one gate.

    available_fn(R) returns memory remaining for newly admitted request-specific
    KV after prefix movement, whole-agent retraction release and retained-running
    future reservations. feasible_fn(R) keeps all runtime constraints (including
    locked prefixes); this helper additionally enforces young-request and K
    preemption bounds. score_fn(R, admitted, progress, credits) returns the *same*
    full transition score as the joint policy and is called exactly twice.

    A cap <= 0 removes that cap, matching manuscript K=0. Request identities are
    object identities, matching the serving executor's actual-admission hooks.
    """
    running = {str(a): tuple(rs) for a, rs in running_by_agent.items()}
    running = {a: rs for a, rs in running.items() if rs}
    initial = frozenset(str(a) for a in incumbent)
    if initial != frozenset(running):
        raise ValueError("request_first incumbent must retain exactly the running-agent prefixes")
    if any(str(agent_fn(r)) != a for a, rs in running.items() for r in rs):
        raise ValueError("request_first running request is grouped under the wrong prefix")
    pending = sorted(tuple(requests), key=order_fn)
    if len({id(r) for r in pending}) != len(pending):
        raise ValueError("request_first waiting request objects must be unique")
    running_ids = {id(r) for rs in running.values() for r in rs}
    if any(id(r) in running_ids for r in pending):
        raise ValueError("request_first request cannot be both waiting and running")
    all_requests = pending + [r for rs in running.values() for r in rs]
    costs = {}
    for req in all_requests:
        raw = float(cost_fn(req))
        if not math.isfinite(raw) or raw < 0 or raw != int(raw):
            raise ValueError("request_first request KV cost must be a finite nonnegative integer")
        costs[id(req)] = int(raw)

    def credit(req, earlier):
        marginal = float(marginal_fn(req, earlier))
        weight = float(age_fn(req))
        if not math.isfinite(marginal) or marginal < 0 or not math.isfinite(weight) or weight < 0:
            raise ValueError("request_first marginal and age must be finite and nonnegative")
        value = marginal * weight
        if not math.isfinite(value):
            raise ValueError("request_first weighted credit is nonfinite")
        return value

    earlier_running = []
    running_priorities = {}
    for req in sorted((r for rs in running.values() for r in rs), key=order_fn):
        running_priorities[id(req)] = _ratio(credit(req, earlier_running), costs[id(req)])
        earlier_running.append(req)
    victim_keys = {a: (max(running_priorities[id(r)] for r in rs),
                       sum(running_priorities[id(r)] for r in rs), a)
                   for a, rs in running.items()}
    victim_order = tuple(sorted(running, key=lambda a: victim_keys[a]))
    protected = {a for a, rs in running.items() if not all(can_retract_fn(r) for r in rs)}

    def preempted(resident):
        return tuple(r for a in sorted(initial - frozenset(resident)) for r in running[a])

    def legal(resident):
        removed = initial - frozenset(resident)
        if removed & protected:
            return False
        count = sum(len(running[a]) for a in removed)
        if preemption_cap > 0 and count > preemption_cap:
            return False
        return bool(feasible_fn(set(resident)))

    def fits(resident, used):
        if not legal(resident):
            return False
        capacity = float(available_fn(set(resident)))
        if not math.isfinite(capacity):
            raise ValueError("request_first available memory must be finite")
        return used < capacity

    resident = set(initial)
    chosen, credits, used = [], [], 0
    attempts, rollback_count, victim_removals = [], 0, 0
    cap = admission_cap if admission_cap > 0 else len(pending)
    while pending and len(chosen) < cap:
        represented = {task_fn(r) for r in chosen}
        ranked = [(r, credit(r, chosen)) for r in pending]
        req, value = max(ranked, key=lambda rc: (
            _ratio(rc[1], costs[id(rc[0])]), task_fn(rc[0]) in represented))
        pending = [r for r in pending if r is not req]
        target = str(agent_fn(req))
        trial = resident | {target}
        new_used = used + costs[id(req)]
        trial_victims = []
        if not fits(trial, new_used):
            pinned = {str(agent_fn(r)) for r in chosen} | {target}
            for victim in victim_order:
                if victim not in trial or victim in pinned or victim in protected:
                    continue
                candidate = trial - {victim}
                removed = initial - frozenset(candidate)
                if preemption_cap > 0 and sum(len(running[a]) for a in removed) > preemption_cap:
                    continue
                # A rejected physical trial is never retained as a candidate
                # allocation and never receives a utility evaluation.
                trial = candidate
                trial_victims.append(victim)
                if fits(trial, new_used):
                    break
        accepted = fits(trial, new_used)
        attempts.append({"request_id": str(getattr(req, "rid", id(req))),
                         "agent_id": target, "admitted": accepted,
                         "tentative_victims": trial_victims[:]})
        if not accepted:
            rollback_count += bool(trial_victims)
            continue
        resident = trial
        victim_removals += len(trial_victims)
        chosen.append(req)
        credits.append(value)
        used = new_used

    progress = math.fsum(credits)
    candidate_score = float(score_fn(set(resident), chosen[:], progress, credits[:]))
    incumbent_score = float(score_fn(set(initial), [], 0.0, []))
    if math.isnan(candidate_score) or math.isnan(incumbent_score):
        raise ValueError("request_first full score cannot be NaN")
    # Empty-incumbent liveness agrees with the manuscript's nonempty-state rule.
    accepted = bool(chosen) and math.isfinite(candidate_score) and (
        not running or candidate_score > incumbent_score)
    final_resident = frozenset(resident) if accepted else initial
    diagnostics = {
        "schema": "topas-request-first-sequential/1", "mode": "request_first",
        "prefix_candidate_enumerations": 0,
        "full_score_evaluations": 2, "request_feasibility_attempts": len(attempts),
        "victim_order": list(victim_order),
        "victim_priority_aggregation": "ascending (max running request density, sum density, agent_id)",
        "running_priority_conditioning": "earlier running requests in stable order_fn order, same frozen context",
        "protected_prefixes": sorted(protected), "construction_victim_removals": victim_removals,
        "final_preempted_agents": len(initial - final_resident),
        "final_preempted_requests": len(preempted(final_resident)),
        "rolled_back_attempts": rollback_count, "attempts": attempts,
        "candidate_score": candidate_score if math.isfinite(candidate_score) else None,
        "incumbent_score": incumbent_score if math.isfinite(incumbent_score) else None,
        "accepted": accepted, "work_conserving_empty_incumbent": not bool(running),
    }
    return RequestFirstPlan(final_resident, tuple(chosen) if accepted else (),
        preempted(final_resident), tuple(credits) if accepted else (),
        progress if accepted else 0.0, used if accepted else 0,
        candidate_score if accepted else incumbent_score, incumbent_score, accepted, diagnostics)
