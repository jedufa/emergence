"""Deterministic tests for Week 3 multi-domain historical discovery inventory."""
from __future__ import annotations

import unittest

from . import discover_scale as ds


class TestDiscoverScale(unittest.TestCase):
    def test_inventory_structure_and_three_axis_separation(self):
        inv = ds.build_mechanism_inventory()
        self.assertEqual(inv["status"], "COMPLETE")
        self.assertEqual(inv["schema"], "eimf.retrospect.discover-scale.v2")
        self.assertFalse(inv["execution_authority"])
        domains = {d["domain"]: d["status"] for d in inv["domains"]}
        self.assertEqual(domains["d2_four_row"], "EXACT_REPLAY_SUPPORTED")
        self.assertEqual(domains["d2_eight_row"], "EXACT_REPLAY_SUPPORTED")
        self.assertEqual(domains["gpu_vector4_native"], "UNSUPPORTED")
        # Three separate ranking axes — never collapsed into one novelty score.
        mids = {m["id"] for m in inv["mechanisms"]}
        for axis in ("by_causal_utility", "by_accessibility", "by_uncertainty_lowest_se_first"):
            self.assertEqual(set(inv["rankings"][axis]), mids)
        self.assertEqual(len(inv["audit"]["unranked_random_sample"]), 3)
        fp = {c["control"] for c in inv["audit"]["false_positive_controls"]}
        self.assertIn("M7_sixrow_cic_hysteresis_diag", fp)
        self.assertIn("M2_d2_three_state_lost_rule", fp)
        self.assertIn("M4_d2_eight_row_refusal_update", fp)

    def test_deterministic_seal_matches(self):
        a = ds.build_mechanism_inventory()
        b = ds.build_mechanism_inventory()
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
