"""Tests for D5 PROSPECTIVE.md power audit, endpoint gate, and native 3-arm rehearsal."""
from __future__ import annotations

import unittest

from . import rehearsal_benchmark as rb


class RehearsalBenchmarkTests(unittest.TestCase):
    def test_prospective_pin_and_exact_power_audit(self):
        self.assertEqual(rb.verify_prospective_pin(), rb.EXPECTED_PROSPECTIVE_SHA256)
        audit = rb.exact_binomial_power_audit()
        self.assertFalse(audit["published_75_establishes_60_power"])

        # Match PROSPECTIVE.md published 75% vs 50% examples (~94.6% at 10%, ~24.9% at 2%).
        self.assertAlmostEqual(audit["sign_test_vs_50_at_75_pct"]["0.10"], 0.946, places=2)
        self.assertAlmostEqual(audit["sign_test_vs_50_at_75_pct"]["0.02"], 0.249, places=2)

        # Demonstrate 60% vs 50% power is drastically lower than 75% vs 50%.
        self.assertLess(audit["sign_test_vs_50_at_60_pct"]["0.10"], 0.40)
        self.assertLess(audit["sign_test_vs_50_at_60_pct"]["0.05"], 0.25)

        # Lower 95% CI > 60% power is even stricter.
        self.assertLess(audit["ci_lower_bound_above_60_power"]["0.70"]["0.10"], 0.50)
        self.assertGreater(audit["required_informative_origins_for_90pct_power_lcb_gt_60"]["0.70"], 200)
        self.assertGreater(audit["required_informative_origins_for_90pct_power_lcb_gt_60"]["0.65"], 900)

    def test_endpoint_26_of_512_forbids_early_stopping(self):
        # Even 40/40 informative wins at 200 completed origins must NOT stop early or pass.
        interim = rb.evaluate_endpoint(
            completed_origins=200,
            informative_origins=40,
            ordinary_wins=40,
            intact_wins=0,
        )
        self.assertFalse(interim["early_stopping_permitted"])
        self.assertEqual(interim["status"], "ENDPOINT_ONLY_INCOMPLETE")
        self.assertEqual(interim["verdict"], "WITHHELD_INCOMPLETE")

        # Missing rows withhold verdict and emit extreme bounds.
        missing = rb.evaluate_endpoint(
            completed_origins=510,
            informative_origins=30,
            ordinary_wins=20,
            intact_wins=10,
            missing_origins=2,
        )
        self.assertEqual(missing["verdict"], "WITHHELD_INCOMPLETE")
        self.assertEqual(missing["conditional_win_fraction_bounds"], [20 / 32, 22 / 32])

        # Full endpoint: 25/512 fails the >=26/512 floor; 26/512 passes floor.
        below = rb.evaluate_endpoint(
            completed_origins=512,
            informative_origins=25,
            ordinary_wins=18,
            intact_wins=7,
        )
        self.assertFalse(below["meets_informative_floor_26_of_512"])
        self.assertEqual(below["verdict"], "UNRESOLVED_INSUFFICIENT_CONTRASTS")

        at_floor = rb.evaluate_endpoint(
            completed_origins=512,
            informative_origins=26,
            ordinary_wins=16,
            intact_wins=10,
        )
        self.assertTrue(at_floor["meets_informative_floor_26_of_512"])
        self.assertTrue(at_floor["meets_practical_target_60pct"])
        self.assertEqual(at_floor["verdict"], "MEETS_PRACTICAL_TARGET")
        lo, hi = at_floor["clopper_pearson_95_ci"]
        self.assertLess(lo, 16 / 26)
        self.assertGreater(hi, 16 / 26)

    def test_native_3arm_living_rehearsal_and_restore(self):
        report = rb.run_native_rehearsal(seeds=(2937091394,), post_restore_ticks=120)
        report_repeat = rb.run_native_rehearsal(seeds=(2937091394,), post_restore_ticks=120)
        self.assertFalse(report["launched_512_origins"])
        self.assertEqual(report["prospective_sha256"], rb.EXPECTED_PROSPECTIVE_SHA256)
        self.assertEqual(len(report["per_seed_results"]), 1)
        row = report["per_seed_results"][0]
        self.assertTrue(row["sham_exact_all_ticks"])
        self.assertTrue(row["restore_byte_identical"])
        self.assertTrue(row["zero_post_window_overrides"])
        self.assertGreater(row["entrants_57600"], 0)
        self.assertEqual(row["active_window_ticks"], 7200)
        self.assertEqual(row["post_restore_ticks"], 120)
        self.assertEqual(row["total_fees_ordinary"], row["total_fees_sham"])
        self.assertEqual(row["ordinary_records"], row["final_records"])
        self.assertGreater(row["entry_snapshot_bytes"], 0)
        self.assertGreater(row["mid_snapshot_bytes"], 0)
        self.assertGreater(row["end_snapshot_bytes"], 0)
        self.assertEqual(report["extrapolation_only_512_origins"]["status"], "extrapolation_only_not_launched")

        # Scientific hash is byte-identical across repeated runs and strictly separated from timings/RSS.
        self.assertEqual(report["scientific_sha256"], report_repeat["scientific_sha256"])
        self.assertEqual(report["scientific_sha256"], rb.compute_scientific_sha256(report))
        self.assertNotIn("wall_seconds", row)
        self.assertNotIn("cpu_seconds_parent_note", row)
        self.assertNotIn("compile_seconds", report)
        self.assertNotIn("total_wall_seconds", report)
        self.assertNotIn("child_max_rss_bytes", report)
        self.assertNotIn("estimated_serial_wall_seconds", report["extrapolation_only_512_origins"])
        meta = report["execution_metadata"]
        for key in (
            "compile_seconds",
            "binary_bytes",
            "total_wall_seconds",
            "parent_cpu_seconds",
            "child_cpu_user_seconds",
            "child_cpu_sys_seconds",
            "child_max_rss_bytes",
            "per_seed_timings",
            "extrapolation_timing_only_512_origins",
        ):
            self.assertIn(key, meta)

        # Mutating execution metadata keeps scientific_sha256 unchanged; mutating scientific output changes it.
        mutated_meta = dict(
            report,
            execution_metadata={**meta, "total_wall_seconds": 999.9, "child_max_rss_bytes": 123456},
        )
        self.assertEqual(rb.compute_scientific_sha256(mutated_meta), report["scientific_sha256"])

        mutated_sci = dict(
            report,
            per_seed_results=[{**row, "intact_changed_pairs": row["intact_changed_pairs"] + 1}],
        )
        self.assertNotEqual(rb.compute_scientific_sha256(mutated_sci), report["scientific_sha256"])


if __name__ == "__main__":
    unittest.main()
