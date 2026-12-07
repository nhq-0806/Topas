"""Task-level TOPAS progress from explicit DAGs and observed LLM service.

This module has no SGLang, NumPy, clock, or tool-runtime dependency. Callers must
pass *controllable LLM service seconds*, excluding tool waits. A successful
request updates its request-service estimator and its stage's cumulative
service; only ``complete_stage`` updates the empirical total-stage profile.

Required request metadata is in ``sampling_params.custom_params`` (SGLang) or
``custom_params`` (plain objects/dicts)::

    {"task_id": "task-1", "workflow_node_id": "node-a",
     "topas_stage_last": False,  # optional; missing/False does not end a stage
     "topas_workflow": {"workflow_id": "workflow-1", "nodes": [
       {"node_id": "node-a", "agent_id": "agent-a", "stage_id": 0,
        "successors": [], "profile_total_service": 10.0,
        "profile_request_service": 2.0}]}}

Every request needs an explicit nonempty ``rid``. Profiles are prior inputs;
future realized durations are never consulted. Snapshots copy all history and
draws, so later observations and candidate order cannot change their estimates.
Nonempty strict conditional stage tails retain their original distribution.
Only an unfinished stage with an empty tail uses an explicit residual backoff:
its successful-request service distribution, or the request-service point prior
when there are no request samples. This finite-support extrapolation is not an
empirical conditional tail and never changes observed service or history.
Exact expectation is used for support products <= ``exact_limit``; otherwise
independent Monte Carlo uses fixed common draws for the entire snapshot.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import itertools
import json
import math
import random
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence


class TaskLPError(ValueError):
    """Invalid task_lp metadata, lifecycle, or empirical support."""


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TaskLPError(f"task_lp: {field_name} must be an explicit nonempty string")
    return value


def _positive(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TaskLPError(f"task_lp: {field_name} must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise TaskLPError(f"task_lp: {field_name} must be a finite positive number")
    return result


def _custom(req: Any) -> Mapping[str, Any]:
    direct = _get(req, "custom_params")
    params = direct if direct is not None else _get(_get(req, "sampling_params"), "custom_params")
    if not isinstance(params, Mapping):
        raise TaskLPError("task_lp: explicit custom_params metadata is required")
    return params


def _rid(req: Any) -> str:
    return _text(_get(req, "rid"), "rid")


@dataclass(frozen=True)
class _Node:
    node_id: str
    agent_id: str
    stage_id: int
    successors: tuple[str, ...]
    profile_total: float
    profile_request: float

    @property
    def pair(self) -> tuple[str, int]:
        return self.agent_id, self.stage_id


@dataclass(frozen=True)
class _Workflow:
    workflow_id: str
    nodes: tuple[_Node, ...]
    topological: tuple[int, ...]
    successor_indices: tuple[tuple[int, ...], ...]
    predecessor_indices: tuple[tuple[int, ...], ...]

    def index(self, node_id: str) -> int:
        for i, node in enumerate(self.nodes):
            if node.node_id == node_id:
                return i
        raise TaskLPError(f"task_lp: node {node_id!r} is absent from workflow {self.workflow_id!r}")


def _workflow(raw: Any) -> _Workflow:
    if not isinstance(raw, Mapping):
        raise TaskLPError("task_lp: custom_params.topas_workflow must contain the explicit DAG")
    workflow_id = _text(raw.get("workflow_id"), "workflow_id")
    rows = raw.get("nodes")
    if not isinstance(rows, (list, tuple)) or not rows:
        raise TaskLPError("task_lp: workflow nodes must be a nonempty list")
    nodes = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise TaskLPError("task_lp: each workflow node must be an object")
        stage = row.get("stage_id")
        if isinstance(stage, bool) or not isinstance(stage, int) or stage < 0:
            raise TaskLPError("task_lp: stage_id must be an explicit nonnegative integer")
        successors = row.get("successors")
        if not isinstance(successors, (list, tuple)):
            raise TaskLPError("task_lp: successors must be an explicit list, including [] for a sink")
        successors = tuple(sorted(_text(s, "successor node_id") for s in successors))
        if len(set(successors)) != len(successors):
            raise TaskLPError("task_lp: duplicate successor edges are invalid")
        nodes.append(_Node(_text(row.get("node_id"), "node_id"),
                           _text(row.get("agent_id"), "agent_id"), stage, successors,
                           _positive(row.get("profile_total_service"), "profile_total_service"),
                           _positive(row.get("profile_request_service"), "profile_request_service")))
    nodes.sort(key=lambda n: n.node_id)
    ids = {n.node_id: i for i, n in enumerate(nodes)}
    if len(ids) != len(nodes):
        raise TaskLPError("task_lp: workflow node_id values must be unique")
    preds: list[list[int]] = [[] for _ in nodes]
    succ = []
    for i, node in enumerate(nodes):
        if any(s not in ids for s in node.successors):
            raise TaskLPError(f"task_lp: missing successor in workflow {workflow_id!r}, node {node.node_id!r}")
        succ.append(tuple(ids[s] for s in node.successors))
        for j in succ[-1]:
            preds[j].append(i)
    indegree = [len(p) for p in preds]
    ready = [i for i, count in enumerate(indegree) if count == 0]
    order = []
    while ready:
        i = ready.pop(0)
        order.append(i)
        for j in succ[i]:
            indegree[j] -= 1
            if indegree[j] == 0:
                ready.append(j)
                ready.sort()
    if len(order) != len(nodes):
        raise TaskLPError(f"task_lp: workflow {workflow_id!r} contains a cycle")
    return _Workflow(workflow_id, tuple(nodes), tuple(order), tuple(succ),
                     tuple(tuple(p) for p in preds))


@dataclass(frozen=True)
class _Request:
    rid: str
    task_id: str
    workflow_id: str
    node_index: int
    stage_last: bool


@dataclass
class _Stage:
    service: float = 0.0
    request_count: int = 0
    completed: bool = False
    started: bool = False


@dataclass
class _Task:
    workflow: _Workflow
    stages: list[_Stage]


def _lp(workflow: _Workflow, weights: Sequence[float]) -> float:
    distance = [0.0] * len(weights)
    for i in reversed(workflow.topological):
        distance[i] = weights[i] + max((distance[j] for j in workflow.successor_indices[i]), default=0.0)
    return max(distance, default=0.0)


@dataclass(frozen=True)
class _TaskSnapshot:
    workflow: _Workflow
    completed: tuple[bool, ...]
    started: tuple[bool, ...]
    supports: tuple[tuple[tuple[float, float], ...], ...]
    draws: tuple[tuple[tuple[float, ...], float], ...]
    mode: str
    support_product: int
    baseline_stderr: float | None
    # Pure-function memoization can be shared across contexts without changing
    # the frozen model, samples, or any candidate's numerical result.
    expected_cache: dict[tuple[float, ...], float] = field(default_factory=dict, compare=False, repr=False)


class TaskProgressContext:
    """Frozen model/data with private memoization; candidates share these draws.

    ``marginal`` accepts only request IDs present when the context was created.
    Hypothetical admissions are treated as a set of distinct request completions;
    several distinct requests on one node subtract their expected service sums.
    """

    __slots__ = ("_tasks", "_requests", "_request_times", "_request_sources", "_active_request_ids", "_cache", "_configuration")

    def __init__(self, tasks: Mapping[str, _TaskSnapshot], requests: Mapping[str, _Request],
                 request_times: Mapping[str, float], request_sources: Mapping[str, str],
                 configuration: Mapping[str, Any], active_request_ids: Iterable[str]):
        self._tasks = MappingProxyType(dict(tasks))
        self._requests = MappingProxyType(dict(requests))
        self._request_times = MappingProxyType(dict(request_times))
        self._request_sources = MappingProxyType(dict(request_sources))
        self._active_request_ids = frozenset(active_request_ids)
        self._configuration = MappingProxyType(dict(configuration))
        self._cache: dict[tuple[str, tuple[float, ...]], float] = {}

    def _request(self, req: Any) -> _Request:
        rid = _rid(req)
        if rid not in self._requests:
            raise TaskLPError(f"task_lp: request {rid!r} is absent from this immutable snapshot")
        return self._requests[rid]

    def _reductions(self, task_id: str, admissions: Iterable[Any]) -> tuple[float, ...]:
        task = self._tasks[task_id]
        parts: list[list[float]] = [[] for _ in task.workflow.nodes]
        seen: set[str] = set()
        for req in admissions:
            record = self._request(req)
            if record.rid in seen:
                continue
            seen.add(record.rid)
            if record.task_id == task_id and record.rid in self._active_request_ids:
                parts[record.node_index].append(self._request_times[record.rid])
        return tuple(math.fsum(p) for p in parts)

    def expected_remaining(self, task_id: str, hypothetical_admissions: Iterable[Any] = ()) -> float:
        if task_id not in self._tasks:
            raise TaskLPError(f"task_lp: task {task_id!r} is absent from this snapshot")
        reductions = self._reductions(task_id, hypothetical_admissions)
        key = task_id, reductions
        if key not in self._cache:
            task = self._tasks[task_id]
            if reductions not in task.expected_cache:
                task.expected_cache[reductions] = math.fsum(
                    probability * _lp(task.workflow, tuple(max(0.0, z - d) for z, d in zip(draw, reductions)))
                    for draw, probability in task.draws)
            self._cache[key] = task.expected_cache[reductions]
        return self._cache[key]

    def marginal(self, req: Any, hypothetical_admissions: Iterable[Any] = ()) -> float:
        record = self._request(req)
        if record.rid not in self._active_request_ids:
            return 0.0
        before = tuple(hypothetical_admissions)
        if any(self._request(r).rid == record.rid for r in before):
            return 0.0
        gain = (self.expected_remaining(record.task_id, before)
                - self.expected_remaining(record.task_id, before + (req,)))
        # The same draws are transformed monotonically; only rounding can be negative.
        return max(0.0, gain)

    def reuse_counts(self, runningreqs: Iterable[Any]) -> dict[str, int]:
        running = {(r.task_id, r.node_index) for r in (self._request(q) for q in runningreqs)
                   if r.rid in self._active_request_ids}
        counts: Counter[str] = Counter()
        for task_id, task in self._tasks.items():
            for i, node in enumerate(task.workflow.nodes):
                if task.completed[i] or task.started[i]:
                    continue
                unfinished = [p for p in task.workflow.predecessor_indices[i] if not task.completed[p]]
                if len(unfinished) == 1 and (task_id, unfinished[0]) in running:
                    counts[node.agent_id] += 1
        return dict(counts)

    def residual_support(self, task_id: str, node_id: str) -> tuple[tuple[float, float], ...]:
        task = self._tasks[task_id]
        return task.supports[task.workflow.index(node_id)]

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "schema": "topas-task-progress-snapshot/1", **dict(self._configuration),
            "tasks": {task_id: {"mode": task.mode, "sample_count": len(task.draws),
                        "support_product": task.support_product,
                        "baseline_monte_carlo_standard_error": task.baseline_stderr}
                      for task_id, task in self._tasks.items()},
            "request_time_sources": dict(self._request_sources),
            "numerical_limitation": "Independent finite empirical stage model; Monte Carlo has sampling error and no deterministic error bound. E[LP] is evaluated with shared draws, never LP(E[Z]).",
        }


class TaskProgressTracker:
    """Observed service ledger and immutable expected-longest-path snapshots.

    ``topas_stage_last=True`` is an explicit single/final-round event. Missing or
    False never ends a stage. Unknown DAGs, missing node IDs and inconsistent
    profiles fail closed. Completed task state is released; request/task ID
    tombstones remain until reset to make duplicate hooks harmless.
    """

    def __init__(self, *, exact_limit: int = 4096, mc_samples: int = 512, seed: int = 0,
                 default_aging_scale: float = 10.0, aging_alpha: float = 0.2):
        if isinstance(exact_limit, bool) or not isinstance(exact_limit, int) or exact_limit < 1:
            raise TaskLPError("task_lp: exact_limit must be a positive integer")
        if isinstance(mc_samples, bool) or not isinstance(mc_samples, int) or mc_samples < 1:
            raise TaskLPError("task_lp: mc_samples must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TaskLPError("task_lp: seed must be an integer")
        self.exact_limit, self.mc_samples, self.seed = exact_limit, mc_samples, seed
        self.default_aging_scale = _positive(default_aging_scale, "default_aging_scale")
        self.aging_alpha = _positive(aging_alpha, "aging_alpha")
        if self.aging_alpha > 1:
            raise TaskLPError("task_lp: aging_alpha must not exceed 1")
        self.reset()

    def reset(self) -> None:
        self._workflows: dict[str, _Workflow] = {}
        self._validated_workflows: dict[str, _Workflow] = {}
        self._request_signatures: dict[str, tuple[str, str, str, bool]] = {}
        self._pair_profiles: dict[tuple[str, int], tuple[float, float]] = {}
        self._tasks: dict[str, _Task] = {}
        self._finished_tasks: dict[str, str] = {}
        self._requests: dict[str, _Request] = {}
        self._completed_requests: dict[str, _Request] = {}
        self._stage_totals: dict[tuple[str, int], list[float]] = {}
        self._request_services: dict[tuple[str, int], list[float]] = {}
        self._request_means: dict[tuple[str, int], float] = {}
        self._frozen_tasks: dict[str, tuple[Any, _TaskSnapshot]] = {}
        self._stage_profile_generation = 0
        self._request_profile_generation = 0
        self._aging: float | None = None
        self._diagnostics: Counter[str] = Counter()

    def observe_request(self, req: Any) -> None:
        params = _custom(req)
        raw_workflow = params.get("topas_workflow")
        try:
            signature = json.dumps(raw_workflow, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise TaskLPError("task_lp: workflow metadata must contain finite JSON-compatible values") from exc
        task_id = _text(params.get("task_id"), "task_id")
        node_id = _text(params.get("workflow_node_id"), "workflow_node_id")
        rid = _rid(req)
        stage_last = params.get("topas_stage_last", False)
        if not isinstance(stage_last, bool):
            raise TaskLPError("task_lp: topas_stage_last, when present, must be bool")
        elapsed = params.get("stage_elapsed")
        if elapsed is not None and (isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
                                    or not math.isfinite(float(elapsed)) or elapsed < 0):
            raise TaskLPError("task_lp: auxiliary stage_elapsed must be finite and nonnegative")
        request_signature = signature, task_id, node_id, stage_last
        old = self._requests.get(rid, self._completed_requests.get(rid))
        if old is not None and self._request_signatures[rid] == request_signature:
            node = self._workflows[old.workflow_id].nodes[old.node_index]
            self._validate_agent(req, node)
            self._diagnostics["request_validation_fastpath"] += 1
            return
        workflow = self._validated_workflows.get(signature)
        if workflow is None:
            workflow = _workflow(raw_workflow)
            self._validated_workflows[signature] = workflow
            self._diagnostics["workflow_validations"] += 1
        index = workflow.index(node_id)
        self._validate_agent(req, workflow.nodes[index])
        previous = self._workflows.get(workflow.workflow_id)
        if previous is not None and previous != workflow:
            raise TaskLPError(f"task_lp: workflow {workflow.workflow_id!r} changed after registration")
        for node in workflow.nodes:
            profile = node.profile_total, node.profile_request
            if node.pair in self._pair_profiles and self._pair_profiles[node.pair] != profile:
                raise TaskLPError(f"task_lp: inconsistent prior profile for agent-stage pair {node.pair!r}")
        record = _Request(rid, task_id, workflow.workflow_id, index, stage_last)
        if old is not None:
            if old != record:
                raise TaskLPError(f"task_lp: request ID {record.rid!r} changed task/node metadata")
            self._request_signatures[rid] = request_signature
            return
        task = self._tasks.get(task_id)
        if task_id in self._finished_tasks:
            raise TaskLPError(f"task_lp: completed task ID {task_id!r} cannot be reused")
        if task is not None and task.workflow != workflow:
            raise TaskLPError(f"task_lp: task {task_id!r} changed workflow")
        if task is not None and task.stages[index].completed:
            raise TaskLPError(f"task_lp: new request for completed stage {node_id!r}")
        self._workflows[workflow.workflow_id] = workflow
        for node in workflow.nodes:
            self._pair_profiles[node.pair] = node.profile_total, node.profile_request
        if task is None:
            task = _Task(workflow, [_Stage() for _ in workflow.nodes])
            self._tasks[task_id] = task
        task.stages[index].started = True
        self._requests[record.rid] = record
        self._request_signatures[rid] = request_signature

    @staticmethod
    def _validate_agent(req: Any, node: _Node) -> None:
        for field_name in ("agent_id", "extra_key"):
            value = _get(req, field_name)
            if value is not None and str(value) != node.agent_id:
                raise TaskLPError(f"task_lp: request {field_name} disagrees with workflow node agent_id")

    def complete_request(self, req: Any, service_seconds: float, *, successful: bool = True) -> bool:
        if not isinstance(successful, bool):
            raise TaskLPError("task_lp: successful must be bool")
        if not successful:
            self._diagnostics["ignored_unsuccessful_completion"] += 1
            return False
        service = _positive(service_seconds, "observed controllable LLM service_seconds")
        self.observe_request(req)
        rid = _rid(req)
        if rid in self._completed_requests:
            self._diagnostics["duplicate_completion"] += 1
            return False
        record = self._requests[rid]
        task = self._tasks[record.task_id]
        stage = task.stages[record.node_index]
        if record.stage_last and any(r.rid != rid and r.task_id == record.task_id
                                     and r.node_index == record.node_index
                                     for r in self._requests.values()):
            raise TaskLPError("task_lp: final-round completion conflicts with another unfinished request on this stage")
        stage.service += service
        stage.request_count += 1
        pair = task.workflow.nodes[record.node_index].pair
        self._request_services.setdefault(pair, []).append(service)
        self._request_profile_generation += 1
        self._request_means.pop(pair, None)
        self._aging = stage.service if self._aging is None else (
            (1.0 - self.aging_alpha) * self._aging + self.aging_alpha * stage.service)
        self._completed_requests[rid] = self._requests.pop(rid)
        if record.stage_last:
            self.complete_stage(record.task_id, task.workflow.nodes[record.node_index].node_id)
        return True

    def complete_stage(self, task_id: str, node_id: str) -> bool:
        task_id, node_id = _text(task_id, "task_id"), _text(node_id, "node_id")
        if task_id in self._finished_tasks:
            self._workflows[self._finished_tasks[task_id]].index(node_id)
            return False
        if task_id not in self._tasks:
            raise TaskLPError(f"task_lp: stage completion for unknown task {task_id!r}")
        task = self._tasks[task_id]
        i = task.workflow.index(node_id)
        stage = task.stages[i]
        if stage.completed:
            return False
        if any(r.task_id == task_id and r.node_index == i for r in self._requests.values()):
            raise TaskLPError("task_lp: cannot complete a stage with unfinished observed requests")
        if stage.request_count == 0 or stage.service <= 0:
            raise TaskLPError("task_lp: stage completion requires observed successful LLM service")
        self._stage_totals.setdefault(task.workflow.nodes[i].pair, []).append(stage.service)
        self._stage_profile_generation += 1
        stage.completed = True
        if all(s.completed for s in task.stages):
            self._finished_tasks[task_id] = task.workflow.workflow_id
            del self._tasks[task_id]
            self._frozen_tasks.pop(task_id, None)
        return True

    def _request_time(self, record: _Request) -> tuple[float, str]:
        node = self._workflows[record.workflow_id].nodes[record.node_index]
        history = self._request_services.get(node.pair, ())
        if not history:
            return node.profile_request, "profile_request_service"
        if node.pair not in self._request_means:
            self._request_means[node.pair] = math.fsum(history) / len(history)
        return self._request_means[node.pair], "empirical_request_service"

    def expected_request_time(self, req: Any) -> float:
        self.observe_request(req)
        rid = _rid(req)
        record = self._requests.get(rid, self._completed_requests.get(rid))
        assert record is not None
        value, source = self._request_time(record)
        self._diagnostics[source + "_queries"] += 1
        return value

    def aging_scale(self, default: float | None = None) -> float:
        fallback = self.default_aging_scale if default is None else _positive(default, "aging default")
        return fallback if self._aging is None else self._aging

    def _support(self, node: _Node, stage: _Stage) -> tuple[tuple[float, float], ...]:
        if stage.completed:
            return ((0.0, 1.0),)
        history = self._stage_totals.get(node.pair)
        totals = history if history else (node.profile_total,)
        residuals = [total - stage.service for total in totals if total > stage.service]
        if not residuals:
            # Extrapolate a positive residual without inventing total-stage
            # observations or altering the accumulated successful service.
            self._diagnostics["empty_tail_backoff_support_builds"] += 1
            total_source = "empirical" if history else "profile"
            self._diagnostics[f"empty_tail_backoff_{total_source}_total_support_builds"] += 1
            request_history = self._request_services.get(node.pair)
            if request_history:
                residuals = list(request_history)
                self._diagnostics["empty_tail_backoff_empirical_request_support_builds"] += 1
            else:
                residuals = [node.profile_request]
                self._diagnostics["empty_tail_backoff_profile_request_support_builds"] += 1
        counts = Counter(residuals)
        return tuple((value, count / len(residuals)) for value, count in sorted(counts.items()))

    def _freeze_task(self, task_id: str, task: _Task) -> _TaskSnapshot:
        state_key = (self._stage_profile_generation, self._request_profile_generation,
                     tuple((s.service, s.completed, s.started) for s in task.stages))
        cached = self._frozen_tasks.get(task_id)
        if cached is not None and cached[0] == state_key:
            self._diagnostics["task_snapshot_cache_hits"] += 1
            return cached[1]
        supports = tuple(self._support(n, s) for n, s in zip(task.workflow.nodes, task.stages))
        product = math.prod(len(support) for support in supports)
        if product <= self.exact_limit:
            draws = tuple((tuple(item[0] for item in combination), math.prod(item[1] for item in combination))
                          for combination in itertools.product(*supports))
            mode, stderr = "exact", 0.0
        else:
            material = json.dumps([self.seed, task_id, task.workflow.workflow_id, supports],
                                  separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            rng = random.Random(int.from_bytes(hashlib.sha256(material).digest(), "big"))
            draws = tuple((tuple(rng.choices([v for v, _ in support],
                                             weights=[p for _, p in support], k=1)[0]
                                 for support in supports), 1.0 / self.mc_samples)
                          for _ in range(self.mc_samples))
            values = [_lp(task.workflow, draw) for draw, _ in draws]
            mean = math.fsum(values) / len(values)
            stderr = (math.sqrt(math.fsum((v - mean) ** 2 for v in values) /
                                (len(values) * (len(values) - 1))) if len(values) > 1 else None)
            mode = "independent_monte_carlo_common_draws"
        frozen = _TaskSnapshot(task.workflow, tuple(s.completed for s in task.stages),
                               tuple(s.started for s in task.stages), supports, draws,
                               mode, product, stderr)
        self._frozen_tasks[task_id] = state_key, frozen
        self._diagnostics["task_snapshot_builds"] += 1
        return frozen

    def snapshot(self, requests: Iterable[Any]) -> TaskProgressContext:
        requested = tuple(requests)
        for req in requested:
            self.observe_request(req)
        records = dict(self._requests)
        for req in requested:
            rid = _rid(req)
            if rid in self._completed_requests:
                records[rid] = self._completed_requests[rid]
        scope = set(self._tasks)
        scope.update(records[_rid(req)].task_id for req in requested)
        tasks = {}
        for task_id in sorted(scope):
            task = self._tasks.get(task_id)
            if task is None:
                workflow = self._workflows[self._finished_tasks[task_id]]
                task = _Task(workflow, [_Stage(completed=True) for _ in workflow.nodes])
            tasks[task_id] = self._freeze_task(task_id, task)
        records = {rid: r for rid, r in records.items() if r.task_id in scope}
        times_and_sources = {rid: self._request_time(r) for rid, r in records.items()}
        return TaskProgressContext(tasks, records,
            {rid: value[0] for rid, value in times_and_sources.items()},
            {rid: value[1] for rid, value in times_and_sources.items()},
            {"exact_limit": self.exact_limit, "configured_monte_carlo_samples": self.mc_samples,
             "seed": self.seed, "stage_independence_assumption": True}, self._requests)

    def service_profile(self) -> dict[str, Any]:
        """JSON-ready diagnostic copy; observed samples never include tool waits."""
        return {"schema": "topas-observed-service-profile/1",
                "tail_policy": "empty_tail_request_service_residual_backoff_v1",
                "tail_policy_details": {
                    "trigger": "unfinished_stage_with_empty_strict_conditional_total_support",
                    "nonempty_conditional_stage_tail": "unchanged",
                    "residual_support": "empirical_successful_request_service_for_agent_stage_else_profile_request_point_prior",
                    "updates_stage_service_or_history": False,
                    "counter_scope": "support_builds_including_rebuilt_snapshots_not_requests_or_unique_tail_events",
                    "cache_key": "stage_and_request_profile_generations"},
                "stage_profile_generation": self._stage_profile_generation,
                "request_profile_generation": self._request_profile_generation,
                "pairs": [{"agent_id": pair[0], "stage_id": pair[1],
                           "profile_total_service": prior[0], "profile_request_service": prior[1],
                           "completed_stage_service": list(self._stage_totals.get(pair, ())),
                           "completed_request_service": list(self._request_services.get(pair, ()))}
                          for pair, prior in sorted(self._pair_profiles.items())],
                "diagnostics": dict(self._diagnostics), "active_tasks": len(self._tasks),
                "active_requests": len(self._requests), "aging_scale": self.aging_scale()}
