"""Behavioral checks with hand-computed independent toy objectives."""
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("joint_search_under_test", ROOT / "sglang/python/sglang/srt/managers/topas_joint_search.py")
search = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = search
spec.loader.exec_module(search)


class JointSearchTests(unittest.TestCase):
    @staticmethod
    def pack(resident, requests, budget, cap=10, retained=(), marginal=None):
        return list(search.greedy_pack(
            resident, retained, requests, budget, cap,
            lambda req: req[2], marginal or (lambda req, chosen: req[3]),
            lambda req: 1.0, lambda req: req[0], lambda req: req[1],
            lambda req: (req[1], req[0])))

    def test_coverage_reservation_prevents_greedy_starvation(self):
        a1 = ("A", "task1", 6, 100)
        a2 = ("A", "task2", 2, 1)
        b = ("B", "task3", 3, 1)
        # Taking a1 would strand B under the strict budget. Reserve B first.
        states = self.pack({"A", "B"}, [a1, a2, b], budget=9, cap=2)
        self.assertEqual(len(states), 1)
        self.assertEqual(set(states[0].requests), {a2, b})

    def test_uncoverable_prefix_or_slot_limit_rejects(self):
        a = ("A", "t", 1, 1)
        b = ("B", "t", 1, 1)
        self.assertEqual(self.pack({"A", "B"}, [a], 10), [])
        self.assertEqual(self.pack({"A", "B"}, [a, b], 10, cap=1), [])

    def test_complementary_branches_and_intermediate_allocations(self):
        a = ("A", "same", 1, 0)
        b = ("B", "same", 1, 0)
        c = ("A", "zzother", 1, 0)
        # Two equal 10s parallel branches. Either 1s service alone has 0
        # progress, both together shorten max(10,10) by exactly 1.
        def marginal(req, chosen):
            return 1.0 if req[1] == "same" and any(r[1] == "same" and r[0] != req[0] for r in chosen) else 0.0
        states = self.pack({"A", "B"}, [a, b, c], 10, marginal=marginal)
        self.assertEqual(states[0].requests, [a, b])
        self.assertEqual(states[0].credits, [0.0, 1.0])
        self.assertEqual(states[0].progress, 1.0)
        self.assertEqual(len(states), 2)

    def test_uses_progress_per_additional_kv(self):
        small = ("A", "a", 1, 2)
        large = ("A", "b", 4, 4)
        self.assertEqual(self.pack({"A"}, [large, small], 10)[0].requests, [small])

    def test_strict_safety_slot_and_determinism(self):
        a = ("A", "a", 4, 1)
        self.assertEqual(self.pack({"A"}, [a], 4), [])
        b = ("A", "b", 1, 1)
        first = self.pack({"A"}, [a, b], 10)
        second = self.pack({"A"}, [b, a], 10)
        self.assertEqual(first, second)

    def test_large_pool_pair_escape_and_initial_final_repairs(self):
        seen = []
        def score(resident):
            seen.append(frozenset(resident))
            if {"A", "B"} <= resident:
                return 2.0 + ("C" in resident)
            return 0.0
        visited = search.hierarchical_sets({"A", "B", "C"}, set(), 1, score)
        self.assertIn(("A", "B"), visited)
        self.assertIn(("A", "B", "C"), visited)
        self.assertEqual(len(seen), len(set(seen)))

    def test_small_pool_enumerates_all_subsets(self):
        visited = search.hierarchical_sets({"A", "B", "C"}, set(), 3, lambda r: len(r))
        self.assertEqual(len(visited), 8)

    def test_restricted_neighborhood_is_only_one_edit(self):
        visited = search.restricted_sets({"A", "B", "C", "D"}, {"A", "B"}, lambda r: len(r))
        self.assertEqual(len(visited), 9)  # incumbent + 2 add + 2 drop + 4 swap
        self.assertNotIn(("A", "B", "C", "D"), visited)
        self.assertNotIn((), visited)
        self.assertEqual(set(search.restricted_sets({"A", "B"}, set(), lambda r: len(r))),
                         {(), ("A",), ("B",)})


if __name__ == "__main__":
    unittest.main()
