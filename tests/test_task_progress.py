"""Independent finite-support oracles for the manuscript's task-level term."""
import copy
import itertools
import json
import math
from pathlib import Path
import sys
import types
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sglang/python/sglang/srt/managers"))
from topas_task_progress import TaskLPError, TaskProgressTracker


def node(name, agent=None, stage=0, successors=(), total=10.0, request=1.0):
    return {"node_id": name, "agent_id": name if agent is None else agent,
            "stage_id": stage, "successors": list(successors),
            "profile_total_service": total, "profile_request_service": request}


def req(rid, task, nodes, current, workflow="graph", last=False, **metadata):
    params = {"task_id": task, "workflow_node_id": current,
              "topas_workflow": {"workflow_id": workflow, "nodes": copy.deepcopy(nodes)},
              **metadata}
    if last is not None:
        params["topas_stage_last"] = last
    current_node = next(n for n in nodes if n["node_id"] == current)
    return types.SimpleNamespace(rid=rid, agent_id=current_node["agent_id"],
        sampling_params=types.SimpleNamespace(custom_params=params))


def train(tracker, definition, totals, tag="train"):
    """Generate only completed historical singleton stages, never inject profiles."""
    row = dict(definition, successors=[])
    for i, total in enumerate(totals):
        r = req(f"{tag}-r-{i}", f"{tag}-t-{i}", [row], row["node_id"],
                workflow=f"{tag}-graph", last=True)
        tracker.complete_request(r, total)


def oracle_expected(nodes, supports, reductions=None):
    """Enumerate independent outcomes and *all graph paths*, not production DP."""
    reductions = reductions or {}
    by_id = {n["node_id"]: n for n in nodes}
    paths = []
    def paths_from(v, current):
        path = current + (v,)
        if not by_id[v]["successors"]:
            paths.append(path)
        else:
            for child in by_id[v]["successors"]:
                paths_from(child, path)
    for v in by_id:
        paths_from(v, ())
    ids = list(by_id)
    answer = 0.0
    for outcome in itertools.product(*(supports[v] for v in ids)):
        probability = math.prod(weight for _, weight in outcome)
        values = {v: max(0.0, value - reductions.get(v, 0.0))
                  for v, (value, _) in zip(ids, outcome)}
        answer += probability * max(sum(values[v] for v in path) for path in paths)
    return answer


class TaskProgressTests(unittest.TestCase):
    def test_chain_exact_reduces_to_truncated_service(self):
        nodes = [node("a", successors=["b"], total=10, request=4), node("b", total=7)]
        r = req("r", "task", nodes, "a")
        c = TaskProgressTracker().snapshot([r])
        self.assertEqual(c.expected_remaining("task"), 17)
        self.assertEqual(c.marginal(r), 4)
        self.assertEqual(c.metadata["tasks"]["task"]["mode"], "exact")

    def test_expectation_outside_max_and_branch_switch(self):
        tracker = TaskProgressTracker()
        a = node("a", total=10, request=1)
        train(tracker, a, [2, 10], "a-history")
        nodes = [a, node("b", total=6, request=1)]
        r = req("r", "task", nodes, "a")
        c = tracker.snapshot([r])
        supports = {"a": [(2, .5), (10, .5)], "b": [(6, 1)]}
        before = oracle_expected(nodes, supports)
        after = oracle_expected(nodes, supports, {"a": 6})
        self.assertEqual(before, 8)
        self.assertNotEqual(before, max(6, 6))
        self.assertAlmostEqual(c.expected_remaining("task"), before)
        self.assertAlmostEqual(c.marginal(r), before-after)
        self.assertEqual(c.marginal(r), 2)

    def test_zero_gain_fork_complementarity_and_telescoping(self):
        nodes = [node("a", request=10), node("b", request=10)]
        a, b = (req(v, "task", nodes, v) for v in ("a", "b"))
        c = TaskProgressTracker().snapshot([a, b])
        self.assertEqual(c.marginal(a), 0)
        self.assertEqual(c.marginal(b), 0)
        self.assertEqual(c.marginal(b, [a]), 10)
        self.assertEqual(c.marginal(a)+c.marginal(b, [a]),
                         c.expected_remaining("task")-c.expected_remaining("task", [a,b]))
        self.assertEqual(c.marginal(a, [a]), 0)

    def test_two_distinct_requests_same_node_subtract_sequentially(self):
        nodes = [node("a", total=10, request=6)]
        a, b = req("a", "task", nodes, "a"), req("b", "task", nodes, "a")
        c = TaskProgressTracker().snapshot([a,b])
        self.assertEqual(c.marginal(a), 6)
        self.assertEqual(c.marginal(b, [a]), 4)
        self.assertEqual(c.expected_remaining("task", [a,a]), 4)

    def test_stage_total_profile_updates_only_at_stage_event(self):
        t = TaskProgressTracker()
        nodes = [node("a", total=20, request=3)]
        a = req("a", "task", nodes, "a", last=None, tool_wait_seconds=9999)
        t.complete_request(a, 2)
        b = req("b", "task", nodes, "a", last=False)
        t.observe_request(b)
        self.assertEqual(t.expected_request_time(b), 2)
        self.assertEqual(t.snapshot([b]).residual_support("task", "a"), ((18, 1),))
        self.assertEqual(t.service_profile()["pairs"][0]["completed_stage_service"], [])
        t.complete_request(b, 5)
        self.assertEqual(t.service_profile()["pairs"][0]["completed_stage_service"], [])
        self.assertTrue(t.complete_stage("task", "a"))
        self.assertEqual(t.service_profile()["pairs"][0]["completed_stage_service"], [7])
        self.assertFalse(t.complete_stage("task", "a"))
        self.assertEqual(t.service_profile()["active_tasks"], 0)

    def test_empirical_conditional_tail_preserves_empirical_weights(self):
        t = TaskProgressTracker()
        a = node("a", total=20, request=1)
        train(t, a, [1,4,4,9])
        r = req("r", "current", [a], "a")
        t.complete_request(r, 2)
        nxt = req("next", "current", [a], "a")
        c = t.snapshot([nxt])
        self.assertEqual(c.residual_support("current", "a"), ((2, 2/3), (7, 1/3)))
        self.assertAlmostEqual(c.expected_remaining("current"), 11/3)
        # The 2-second current round has not become a total-stage sample.
        self.assertEqual(t.service_profile()["pairs"][0]["completed_stage_service"], [1,4,4,9])

    def test_completed_stage_zero_ignores_empty_conditional_tail(self):
        t = TaskProgressTracker()
        nodes = [node("a", successors=["b"], total=1), node("b", total=4)]
        a = req("a", "task", nodes, "a", last=True)
        t.complete_request(a, 7)
        b = req("b", "task", nodes, "b")
        c = t.snapshot([a,b])
        self.assertEqual(c.residual_support("task", "a"), ((0,1),))
        self.assertEqual(c.expected_remaining("task"), 4)
        self.assertEqual(c.marginal(a), 0)

    def test_empty_tail_uses_observed_service_for_same_agent_stage(self):
        tracker = TaskProgressTracker()
        stage = node("a", total=2)
        r = req("r", "task", [stage], "a")
        tracker.complete_request(r, 3)
        self.assertEqual(tracker.snapshot([r]).expected_remaining("task"), 3)

    def test_aborts_preemption_and_tool_wait_do_not_pollute_observations(self):
        t = TaskProgressTracker()
        a = node("a", total=20)
        r = req("r", "task", [a], "a", tool_wait_seconds=10000, stage_elapsed=12345)
        t.observe_request(r)
        self.assertFalse(t.complete_request(r, 1000, successful=False))
        self.assertEqual(t.snapshot([r]).expected_remaining("task"), 20)
        self.assertEqual(t.aging_scale(), 10)
        t.complete_request(r, 2)
        self.assertEqual(t.snapshot([r]).expected_remaining("task"), 18)
        self.assertEqual(t.service_profile()["pairs"][0]["completed_request_service"], [2])

    def test_duplicate_completion_and_stage_hook_are_idempotent(self):
        t = TaskProgressTracker()
        a = node("a")
        r = req("r", "task", [a], "a", last=True)
        self.assertTrue(t.complete_request(r, 3))
        self.assertFalse(t.complete_request(r, 3))
        self.assertFalse(t.complete_stage("task", "a"))
        self.assertEqual(t.service_profile()["pairs"][0]["completed_stage_service"], [3])
        self.assertEqual(t.service_profile()["pairs"][0]["completed_request_service"], [3])
        self.assertEqual(t.snapshot([r]).expected_remaining("task"), 0)

    def test_aging_matches_cumulative_stage_service_ema(self):
        t = TaskProgressTracker()
        nodes = [node("a", total=100)]
        t.complete_request(req("r1", "task", nodes, "a"), 2)
        self.assertEqual(t.aging_scale(), 2)
        t.complete_request(req("r2", "task", nodes, "a"), 3)
        self.assertAlmostEqual(t.aging_scale(), .8*2+.2*5)
        t.reset()
        self.assertEqual(t.aging_scale(17), 17)
        self.assertEqual(t.aging_scale(), 10)

    def test_snapshot_is_unchanged_after_observation_and_metadata_mutation(self):
        t = TaskProgressTracker()
        nodes = [node("a", total=10, request=4)]
        r = req("r", "task", nodes, "a")
        old = t.snapshot([r])
        metadata = old.metadata
        metadata["tasks"]["task"]["mode"] = "changed"
        t.complete_request(r, 3)
        self.assertEqual(old.expected_remaining("task"), 10)
        self.assertEqual(old.marginal(r), 4)
        self.assertEqual(old.metadata["tasks"]["task"]["mode"], "exact")
        self.assertEqual(t.snapshot([r]).expected_remaining("task"), 7)

    def test_reuse_distinguishes_tasks_nodes_and_shared_agents(self):
        nodes = [node("a", successors=["b","c"]),
                 node("b", agent="shared", stage=1, successors=["d"]),
                 node("c", agent="shared", stage=2, successors=["d"]),
                 node("d", stage=3)]
        t = TaskProgressTracker()
        a1 = req("a1", "task1", nodes, "a")
        a2 = req("a2", "task2", nodes, "a")
        c = t.snapshot([a1,a2])
        self.assertEqual(c.reuse_counts([a1]), {"shared":2})
        self.assertEqual(c.reuse_counts([a1,a2]), {"shared":4})
        t.complete_request(a1, 1)
        t.complete_stage("task1","a")
        b = req("b", "task1", nodes, "b", last=True)
        t.complete_request(b, 1)
        cr = req("c", "task1", nodes, "c")
        c2 = t.snapshot([cr,a2])
        self.assertEqual(c2.reuse_counts([cr]), {"d":1})
        self.assertEqual(c2.reuse_counts([a2]), {"shared":2})

    def test_monte_carlo_repeatable_common_draws_and_oracle_error(self):
        t = TaskProgressTracker(exact_limit=16, mc_samples=512, seed=7)
        nodes = [node(str(i), total=10, request=1) for i in range(8)]
        for n in nodes:
            train(t, n, [1,9], "h"+n["node_id"])
        requests = [req("r"+n["node_id"], "task", nodes, n["node_id"]) for n in nodes]
        c1 = t.snapshot(requests)
        c2 = t.snapshot(reversed(requests))
        supports = {n["node_id"]: [(1,.5),(9,.5)] for n in nodes}
        exact = oracle_expected(nodes, supports)
        self.assertLess(abs(c1.expected_remaining("task")-exact), .2)
        self.assertEqual(c1.expected_remaining("task"), c2.expected_remaining("task"))
        self.assertEqual(c1.marginal(requests[0]), c2.marginal(requests[0]))
        gains = sum(c1.marginal(r, requests[:i]) for i,r in enumerate(requests))
        self.assertAlmostEqual(gains, c1.expected_remaining("task")-
                               c1.expected_remaining("task", requests))
        self.assertEqual(c1.metadata["tasks"]["task"]["sample_count"], 512)
        self.assertEqual(c1.metadata["tasks"]["task"]["mode"], "independent_monte_carlo_common_draws")

    def test_invalid_metadata_and_inconsistent_catalog_are_rejected(self):
        a = node("a")
        for bad in [types.SimpleNamespace(rid="x"), req("x","t",[a],"a",last="yes")]:
            with self.assertRaises(TaskLPError):
                TaskProgressTracker().observe_request(bad)
        cycle = [node("a", successors=["b"]),node("b", successors=["a"])]
        with self.assertRaisesRegex(TaskLPError,"cycle"):
            TaskProgressTracker().observe_request(req("r","t",cycle,"a"))
        missing = [node("a", successors=["unknown"])]
        with self.assertRaisesRegex(TaskLPError,"missing successor"):
            TaskProgressTracker().observe_request(req("r","t",missing,"a"))
        t = TaskProgressTracker()
        t.observe_request(req("r","t",[a],"a"))
        with self.assertRaisesRegex(TaskLPError,"changed"):
            t.observe_request(req("s","s",[node("a",total=11)],"a"))

    def test_expected_request_time_registers_and_requires_frozen_metadata(self):
        t = TaskProgressTracker()
        r = req("r","task",[node("a",request=4)],"a")
        self.assertEqual(t.expected_request_time(r),4)
        self.assertEqual(t.service_profile()["active_requests"],1)
        with self.assertRaisesRegex(TaskLPError,"absent from this immutable snapshot"):
            t.snapshot([r]).marginal(types.SimpleNamespace(rid="new"))

    def test_last_round_conflict_fails_before_recording_service(self):
        t = TaskProgressTracker()
        nodes=[node("a")]
        a,b=req("a","t",nodes,"a",last=True),req("b","t",nodes,"a")
        t.observe_request(a)
        t.observe_request(b)
        with self.assertRaisesRegex(TaskLPError,"conflicts"):
            t.complete_request(a,2)
        self.assertEqual(t.service_profile()["pairs"][0]["completed_request_service"],[])
        self.assertEqual(t.aging_scale(),10)

    def test_same_agent_distinct_nodes_do_not_share_elapsed_state(self):
        t = TaskProgressTracker()
        nodes = [node("a",agent="shared",total=10),node("b",agent="shared",total=10)]
        a,b=req("a","t",nodes,"a"),req("b","t",nodes,"b")
        t.complete_request(a,3)
        c=t.snapshot([a,b])
        self.assertEqual(c.residual_support("t","a"),((7,1),))
        self.assertEqual(c.residual_support("t","b"),((10,1),))
        self.assertEqual(c.marginal(a),0)  # Already completed request cannot be credited again.
        self.assertEqual(c.expected_remaining("t",[a]),10)

    def test_diamond_exact_expectation_against_path_enumeration(self):
        t=TaskProgressTracker()
        nodes=[node("a",successors=["b","c"],total=10),
               node("b",successors=["d"],total=10),
               node("c",successors=["d"],total=10),node("d",total=10)]
        supports={}
        for i,n in enumerate(nodes):
            samples=[i+1,i+4]
            train(t,n,samples,"hist"+n["node_id"])
            supports[n["node_id"]]=[(samples[0],.5),(samples[1],.5)]
        requests=[req(n["node_id"],"t",nodes,n["node_id"]) for n in nodes]
        c=t.snapshot(requests)
        self.assertAlmostEqual(c.expected_remaining("t"),oracle_expected(nodes,supports))
        before=[]
        reductions={}
        for r,n in zip(requests,nodes):
            base=oracle_expected(nodes,supports,reductions)
            reductions[n["node_id"]]=t.expected_request_time(r)
            self.assertAlmostEqual(c.marginal(r,before),base-oracle_expected(nodes,supports,reductions))
            before.append(r)

    def test_mc_single_draw_metadata_is_strict_json_serializable(self):
        t=TaskProgressTracker(exact_limit=1,mc_samples=1)
        n=node("a")
        train(t,n,[1,9])
        c=t.snapshot([req("r","current",[n],"a")])
        self.assertIsNone(c.metadata["tasks"]["current"]["baseline_monte_carlo_standard_error"])
        json.dumps(c.metadata,allow_nan=False)

    def test_extra_key_identity_and_cached_metadata_mutation_are_checked(self):
        t=TaskProgressTracker()
        r=req("r","task",[node("a")],"a")
        del r.agent_id
        r.extra_key="a"
        t.observe_request(r)
        t.observe_request(r)
        self.assertEqual(t.service_profile()["diagnostics"]["workflow_validations"],1)
        self.assertEqual(t.service_profile()["diagnostics"]["request_validation_fastpath"],1)
        r.extra_key="wrong"
        with self.assertRaisesRegex(TaskLPError,"extra_key"):
            t.observe_request(r)
        r.extra_key="a"
        r.sampling_params.custom_params["topas_workflow"]["nodes"][0]["profile_total_service"]=11
        with self.assertRaisesRegex(TaskLPError,"changed"):
            t.observe_request(r)

    def test_cached_draws_and_lp_are_reused_without_mutating_old_context(self):
        t=TaskProgressTracker(exact_limit=1,mc_samples=512)
        n=node("a",total=20)
        train(t,n,[3,9])
        r=req("r","t",[n],"a")
        first=t.snapshot([r])
        gain=first.marginal(r)
        builds=t.service_profile()["diagnostics"]["task_snapshot_builds"]
        second=t.snapshot([r])
        self.assertEqual(second.marginal(r),gain)
        self.assertEqual(t.service_profile()["diagnostics"]["task_snapshot_builds"],builds)
        self.assertGreater(t.service_profile()["diagnostics"]["task_snapshot_cache_hits"],0)
        t.complete_request(r,1)
        third=t.snapshot([r])
        self.assertEqual(first.marginal(r),gain)
        self.assertEqual(third.marginal(r),0)
        self.assertGreater(t.service_profile()["diagnostics"]["task_snapshot_builds"],builds)


if __name__ == "__main__":
    unittest.main(verbosity=2)
