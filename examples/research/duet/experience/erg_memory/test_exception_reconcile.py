"""Unit tests for read-only ERG-memory exception reconciliation and 4-category export."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

if __package__:
    from . import exception_reconcile as er
    from .exchange import sums
else:
    _exp_root = str(Path(__file__).resolve().parents[1])
    if _exp_root not in sys.path:
        sys.path.insert(0, _exp_root)
    from erg_memory import exception_reconcile as er
    from erg_memory.exchange import sums


class ExceptionReconcileTests(unittest.TestCase):
    def test_exception_record_reconciliation(self):
        exc = er.reconcile_exception_record()
        self.assertEqual(exc["state"], "held")
        self.assertEqual(exc["audit_state"], "not_started")
        self.assertEqual(exc["terminal_reason"], "gpu_telemetry_unknown")
        self.assertIsNone(exc["native_receipt_sha256"])
        self.assertFalse(exc["contributes_evidence"])
        self.assertEqual(exc["assigned_rows"], 49152)
        self.assertEqual(exc["committed_batches"], 175)
        self.assertEqual(exc["committed_rows"], 22400)
        self.assertEqual(exc["uncommitted_rows"], 26752)
        self.assertEqual(exc["in_flight_rows_last_observed"], 128)
        self.assertEqual(exc["execution_metadata"]["charged_gpu_seconds"], 0)
        self.assertEqual(exc["blank_lag3_survivors_in_blank8192"], 1)
        self.assertEqual(
            set(exc["registered_exception_intersections"]),
            {"blank_exchange", "copy", "fresh", "copy_exchange", "fresh_exchange"},
        )
        self.assertTrue(
            all(v == "unresolved_exception_panel_held" for v in exc["registered_exception_intersections"].values())
        )

    def test_independent_rational_solver_and_duration_bounds(self):
        audit = er.reconcile_sums_and_duration()
        self.assertEqual(audit["rank"], 13)
        self.assertTrue(audit["independent_matches_sums_py"])
        self.assertEqual(audit["unobserved_panels"], ["exception"])
        self.assertEqual(audit["separate_subtraction_checks_in_sums_py"], 0)
        self.assertEqual(audit["identified_totals"]["blank"], 115232152)
        self.assertEqual(audit["identified_totals"]["copy"], 115785263)
        self.assertEqual(audit["identified_totals"]["fresh"], 115079692)
        self.assertFalse(audit["subtraction_crosscheck"]["LB_and_XB_separated_by_subtraction"])
        self.assertTrue(audit["subtraction_crosscheck"]["LB_and_XB_identified_by_link_panels"])

        # Negative aggregate lower bounds (with positive upper bounds) cannot establish
        # a positive shared-failure lower bound and do not falsify the underlying claim.
        self.assertEqual(audit["duration_joint_prediction_verdict"], "unresolved")
        self.assertFalse(audit["duration_joint_prediction_positive_lb_established"])
        self.assertIn("do not falsify", audit["duration_joint_prediction_note"])
        self.assertFalse(audit["duration_joint_predictions"]["blank_exchange_vs_blank_lag3"]["paired_counts_complete"])
        for key, row in audit["duration_joint_predictions"].items():
            self.assertLess(row["joint_failure_ticks_bounds"][0], 0, key)
            self.assertGreater(row["joint_failure_ticks_bounds"][1], 0, key)
            self.assertFalse(row["positive_lower_bound_established"], key)
            self.assertTrue(row["upper_bound_positive"], key)
            self.assertEqual(row["verdict"], "unresolved", key)
            self.assertIn("do not falsify", row["verdict_reason"], key)

        # fresh_marks.json verified complete and bounds match.
        fm = audit["fresh_marks"]
        self.assertEqual(fm["state"], "completed")
        self.assertEqual(fm["audit_state"], "verified_complete")
        self.assertEqual(fm["committed_rows"], 16384)
        self.assertEqual(fm["survivors"], {"fresh_withdraw": 105, "fresh_row3": 111})
        self.assertEqual(fm["bounds"]["all_three"], [88, 94])
        self.assertEqual(fm["bounds"]["intact_and_all_without_row3"], [1, 7])
        self.assertEqual(fm["bounds"]["intact_and_row3_without_all"], [11, 17])
        self.assertEqual(fm["bounds"]["either_removal_but_not_intact"], [10, 16])

    def test_independent_rref_rejects_inconsistent_system(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            er.independent_rref_solve({"a": ((sums.F,), 10), "b": ((sums.F,), 12)}, sums.ARMS)

    def test_four_category_export_and_insufficiency_proof(self):
        proof = er.prove_marginal_joint_entry_insufficient()
        self.assertFalse(proof["marginal_joint_entry_sufficient"])
        hi = proof["high_cross_entry_witness"]
        lo = proof["zero_cross_entry_witness"]
        for key in ("assigned_origins", "copy_entrants", "fresh_entrants", "joint_entrants",
                    "consistent_copy_winners", "consistent_fresh_winners"):
            self.assertEqual(hi[key], lo[key])
        self.assertEqual((hi["copy_winners_where_fresh_entered"], hi["fresh_winners_where_copy_entered"]), (100, 50))
        self.assertEqual((lo["copy_winners_where_fresh_entered"], lo["fresh_winners_where_copy_entered"]), (0, 0))

        # Tampered digest or impossible inclusion fails closed.
        bad_digest = dict(hi, copy_winners_where_fresh_entered=99)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            er.validate_four_category_export(bad_digest)

        bad_row = [{"copy_entered": False, "fresh_entered": True,
                    "consistent_copy_winner": True, "consistent_fresh_winner": False}]
        with self.assertRaisesRegex(ValueError, "entered under copy"):
            er.build_four_category_export(bad_row)

    def test_full_audit_report_separates_closed_and_unresolved(self):
        report = er.build_audit_report()
        report_again = er.build_audit_report()
        self.assertEqual(report["execution_authority"], False)
        self.assertEqual(report["scientific_sha256"], report_again["scientific_sha256"])
        self.assertEqual(report["scientific_sha256"], er.compute_scientific_sha256(report))
        self.assertEqual(report["sums_and_duration"]["duration_joint_prediction_verdict"], "unresolved")
        self.assertNotIn("updated_at", report["exception"])
        self.assertNotIn("charged_gpu_seconds", report["exception"])
        self.assertIn("updated_at", report["execution_metadata"])
        self.assertIn("charged_gpu_seconds", report["execution_metadata"])

        # Mutating execution metadata leaves scientific_sha256 byte-identical.
        mutated_meta = dict(
            report,
            execution_metadata={
                **report["execution_metadata"],
                "updated_at": "2099-01-01T00:00:00Z",
                "charged_gpu_seconds": 99999,
            },
        )
        self.assertEqual(er.compute_scientific_sha256(mutated_meta), report["scientific_sha256"])

        # Mutating a scientific field changes scientific_sha256.
        mutated_sci = dict(
            report,
            sums_and_duration={
                **report["sums_and_duration"],
                "rank": 12,
            },
        )
        self.assertNotEqual(er.compute_scientific_sha256(mutated_sci), report["scientific_sha256"])

        self.assertGreaterEqual(len(report["closed_from_committed_data"]), 5)
        self.assertGreaterEqual(len(report["unresolved_requires_custodian_or_gpu"]), 5)
        self.assertTrue(
            any("unresolved" in x and "do not falsify" in x for x in report["unresolved_requires_custodian_or_gpu"])
        )
        self.assertTrue(
            any("unresolved" in x and "not falsified" in x for x in report["closed_from_committed_data"])
        )
        self.assertFalse(
            any("fails:" in x.lower() or "falsified" in x.lower().replace("not falsified", "") for x in report["closed_from_committed_data"])
        )


if __name__ == "__main__":
    unittest.main()
