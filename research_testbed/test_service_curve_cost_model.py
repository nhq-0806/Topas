#!/usr/bin/env python3
"""Unit tests for service_curve_cost_model.py."""

from __future__ import annotations

import unittest

from research_testbed.service_curve_cost_model import (
    DEFAULT_PROFILE_PATH,
    ServiceCurveCostModel,
    load_default_cost_model,
)


def _toy_profile():
    return {
        "summary": {
            "prefill": [
                {
                    "batch_size": 1,
                    "actual_prefill_tokens": {"median": 100.0},
                    "prefill_latency_sec": {"median": 1.0},
                },
                {
                    "batch_size": 1,
                    "actual_prefill_tokens": {"median": 200.0},
                    "prefill_latency_sec": {"median": 3.0},
                },
                {
                    "batch_size": 4,
                    "actual_prefill_tokens": {"median": 100.0},
                    "prefill_latency_sec": {"median": 2.0},
                },
                {
                    "batch_size": 4,
                    "actual_prefill_tokens": {"median": 200.0},
                    "prefill_latency_sec": {"median": 6.0},
                },
            ],
            "decode": [
                {
                    "concurrency": 1,
                    "prompt_tokens": {"median": 100.0},
                    "median_itl_ms": {"median": 10.0},
                },
                {
                    "concurrency": 1,
                    "prompt_tokens": {"median": 200.0},
                    "median_itl_ms": {"median": 20.0},
                },
                {
                    "concurrency": 4,
                    "prompt_tokens": {"median": 100.0},
                    "median_itl_ms": {"median": 15.0},
                },
                {
                    "concurrency": 4,
                    "prompt_tokens": {"median": 200.0},
                    "median_itl_ms": {"median": 30.0},
                },
            ],
        }
    }


class ServiceCurveCostModelTest(unittest.TestCase):
    def test_parse_profile(self) -> None:
        model = ServiceCurveCostModel.from_profile_dict(_toy_profile())
        self.assertEqual(model.profiled_prefill_batch_sizes, (1, 4))
        self.assertEqual(model.profiled_decode_concurrency, (1, 4))
        self.assertEqual(model.to_debug_dict()["prefill_points"], 4)

    def test_prefill_token_interpolation(self) -> None:
        model = ServiceCurveCostModel.from_profile_dict(_toy_profile())
        self.assertAlmostEqual(model.estimate_prefill_sec(150, 1), 2.0)

    def test_prefill_batch_interpolation(self) -> None:
        model = ServiceCurveCostModel.from_profile_dict(_toy_profile())
        # batch=2 lies 1/3 of the way from batch 1 to batch 4.
        # token=150 => batch1 latency=2, batch4 latency=4.
        self.assertAlmostEqual(model.estimate_prefill_sec(150, 2), 2.6666666667)

    def test_decode_context_and_concurrency_interpolation(self) -> None:
        model = ServiceCurveCostModel.from_profile_dict(_toy_profile())
        # context=150 => c1 step=15ms, c4 step=22.5ms.
        # concurrency=2 is 1/3 of the way from 1 to 4 => 17.5ms.
        self.assertAlmostEqual(model.estimate_decode_step_sec(2, 150), 0.0175)
        self.assertAlmostEqual(
            model.estimate_decode_sec(10, concurrency=2, context_tokens=150),
            0.175,
        )

    def test_non_positive_tokens_are_zero(self) -> None:
        model = ServiceCurveCostModel.from_profile_dict(_toy_profile())
        self.assertEqual(model.estimate_prefill_sec(0, 1), 0.0)
        self.assertEqual(
            model.estimate_decode_sec(0, concurrency=1, context_tokens=100),
            0.0,
        )

    def test_default_profile_loads_when_present(self) -> None:
        if not DEFAULT_PROFILE_PATH.exists():
            self.skipTest(f"missing {DEFAULT_PROFILE_PATH}")
        model = load_default_cost_model()
        self.assertGreater(len(model.prefill_points), 0)
        self.assertGreater(len(model.decode_points), 0)
        self.assertGreater(model.estimate_prefill_sec(128, 1), 0.0)
        self.assertGreater(
            model.estimate_decode_step_sec(concurrency=1, context_tokens=128),
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
