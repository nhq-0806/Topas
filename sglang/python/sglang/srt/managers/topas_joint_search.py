"""Manuscript GreedyPack and hierarchical prefix-set generation.

Reconstructed from sections/04_method.tex, not recovered historical source.
This module has no serving/GPU dependency. Callbacks share one frozen progress
context per scheduling event, including common draws for numerical expectations.
"""

from dataclasses import dataclass
from itertools import combinations
import math


@dataclass
class Allocation:
    requests: list
    credits: list
    progress: float
    dynamic_tokens: int


def greedy_pack(resident, retained_agents, requests, available, admission_cap,
                cost_fn, marginal_fn, age_fn, agent_fn, task_fn, order_fn):
    """Emit every fully covered feasible intermediate allocation.

    ``available`` is the residual dynamic budget AFTER prefix transitions and
    retained-running reservations. A strict boundary mirrors PrefillAdder's
    safety slot. An uncovered prefix reserves a slot and its cheapest remaining
    request before optional choices are considered. Zero marginal choices are
    allowed, so completing complementary branches is representable.
    """
    resident = set(resident)
    covered = set(retained_agents) & resident
    remaining = sorted((r for r in requests if agent_fn(r) in resident), key=order_fn)
    cap = admission_cap if admission_cap > 0 else len(remaining)
    chosen, credits, used, progress = [], [], 0, 0.0
    costs = {id(r): max(0, int(cost_fn(r))) for r in remaining}

    def can_cover(pool, uncovered, slots, budget):
        if len(uncovered) > slots:
            return False
        cheapest = {}
        for req in pool:
            aid = agent_fn(req)
            if aid in uncovered:
                cheapest[aid] = min(cheapest.get(aid, math.inf), costs[id(req)])
        return (set(cheapest) == uncovered and
                (not uncovered or sum(cheapest.values()) < budget))

    if not can_cover(remaining, resident - covered, cap, available):
        return
    if covered == resident:
        yield Allocation([], [], 0.0, 0)

    while remaining and len(chosen) < cap:
        represented = {task_fn(r) for r in chosen}
        fitting = []
        for req in remaining:
            cost = costs[id(req)]
            if used + cost >= available:
                continue
            new_uncovered = resident - covered - {agent_fn(req)}
            others = [r for r in remaining if r is not req]
            if not can_cover(others, new_uncovered, cap - len(chosen) - 1,
                             available - used - cost):
                continue
            marginal = max(0.0, float(marginal_fn(req, chosen)))
            credit = float(age_fn(req)) * marginal
            if not math.isfinite(credit):
                raise ValueError("nonfinite task admission credit")
            ratio = credit / cost if cost else (math.inf if credit > 0 else 0.0)
            # Stable order wins the final tie. The represented-task tie is
            # relevant particularly for zero-gain complementary fork branches.
            fitting.append((ratio, task_fn(req) in represented, req, credit))
        if not fitting:
            break
        best = max(fitting, key=lambda entry: (entry[0], entry[1]))
        _, _, req, credit = best
        chosen.append(req)
        credits.append(credit)
        used += costs[id(req)]
        progress += credit
        covered.add(agent_fn(req))
        remaining = [r for r in remaining if r is not req]
        if covered == resident:
            yield Allocation(chosen[:], credits[:], progress, used)


def hierarchical_sets(pool, incumbent, enum_limit, evaluate):
    """Evaluate all manuscript prefix sets, memoizing Phi via ``evaluate``.

    ``evaluate`` returns the best full score for a set, or -inf. It must save
    every emitted allocation for final selection. The incumbent is also added
    as an explicit no-admission allocation by the serving adapter.
    """
    pool, incumbent = set(pool), set(incumbent)
    visited = {}

    def phi(resident):
        key = tuple(sorted(resident))
        if key not in visited:
            visited[key] = float(evaluate(set(resident)))
        return visited[key]

    def repair(resident):
        for aid in sorted(resident):
            phi(resident - {aid})
            for outside in sorted(pool - resident):
                phi((resident - {aid}) | {outside})

    if len(pool) <= enum_limit:
        ordered = sorted(pool)
        for count in range(len(ordered) + 1):
            for subset in combinations(ordered, count):
                phi(set(subset))
    else:
        current = set(incumbent)
        phi(current)
        repair(current)
        tested_pairs = False
        while True:
            baseline = phi(current)
            singles = [(phi(current | {aid}), aid) for aid in sorted(pool - current)]
            if singles:
                best_score = max(score for score, _ in singles)
                if best_score > baseline:
                    aid = next(aid for score, aid in singles if score == best_score)
                    current.add(aid)
                    continue
            if tested_pairs:
                break
            tested_pairs = True
            pairs = [(phi(current | set(pair)), pair)
                     for pair in combinations(sorted(pool - current), 2)]
            if not pairs:
                break
            best_score = max(score for score, _ in pairs)
            if best_score <= baseline:
                break
            pair = next(pair for score, pair in pairs if score == best_score)
            current.update(pair)
        repair(current)
    phi(incumbent)
    return visited


def restricted_sets(pool, incumbent, evaluate):
    """One-edit prefix neighborhood; no enumeration, expansion path, or pairs.

    Predeclared search ablation: same allocator, score, and incumbent, restricted
    to one agent addition, deletion, or replacement at this event. This is a
    restricted joint search, not a claim to remove all joint decisions.
    """
    pool, incumbent = set(pool), set(incumbent)
    candidates = {tuple(sorted(incumbent))}
    for outside in sorted(pool - incumbent):
        candidates.add(tuple(sorted(incumbent | {outside})))
    for inside in sorted(incumbent):
        candidates.add(tuple(sorted(incumbent - {inside})))
        for outside in sorted(pool - incumbent):
            candidates.add(tuple(sorted((incumbent - {inside}) | {outside})))
    return {key: float(evaluate(set(key))) for key in sorted(candidates)}
