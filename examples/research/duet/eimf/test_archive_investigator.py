"""Regression and capability tests for the deterministic EIMF archive investigator."""
from __future__ import annotations

import copy
from pathlib import Path
import unittest

from . import archive_investigator as ai
from .records import unseal


class ArchiveInvestigatorTests(unittest.TestCase):
    def test_donor_169945_symbolic_recovery_and_unseen_validation(self):
        envelope = ai.investigate_donor_169945()
        payload = unseal(envelope, "archive-investigation")
        self.assertEqual(payload["protocol"], ai.SCHEMA)
        self.assertEqual(envelope["execution_authority"], False)
        self.assertEqual(payload["donor"]["uid"], 169945)
        self.assertEqual(payload["donor"]["seed"], 1782119077)

        # Mandatory symbolic closed-form recovery from train lengths 2, 4, 6 only.
        self.assertEqual(payload["step_recurrence"]["a"], "-1")
        self.assertEqual(payload["step_recurrence"]["b"], "-1")
        self.assertEqual(payload["step_recurrence"]["c"], "0")
        self.assertTrue(payload["step_recurrence"]["is_alternating"])
        self.assertTrue(payload["step_recurrence"]["exact_clipped"])
        self.assertEqual(payload["closed_form"]["expression"], "h(2k) = -18 + 8k - 14g")
        self.assertEqual(payload["classification"], "exact_identity")

        # Validate zero residual on unseen length-8 matched-suffix pair + lengths 10 & 12.
        rivals = payload["rival_comparison"]
        self.assertEqual(rivals["winner"], "alternating_parity")
        by_name = {m["name"]: m for m in rivals["models"]}
        parity = by_name["alternating_parity"]
        self.assertTrue(parity["train"]["exact"])
        self.assertTrue(parity["unseen"]["exact"])
        self.assertEqual(parity["unseen"]["evaluated"], 8)
        self.assertEqual(parity["unseen"]["exact_matches"], 8)
        self.assertEqual(parity["unseen"]["counterexamples"], [])

        # Confirm rival models fail on unseen trajectories and retain counterexamples.
        for rival_name in ("constant", "last_meal_only", "last_two_outcomes", "last_three_balances", "total_good_meals"):
            rival = by_name[rival_name]
            self.assertFalse(rival["unseen"]["exact"], f"{rival_name} should fail on unseen")
            self.assertGreater(len(rival["unseen"]["counterexamples"]), 0)

        # Matched-suffix pair: identical last 2 outcomes and last 3 balances, different h(8).
        a1 = ai.build_meal_trace_case("01101010", "A")
        a2 = ai.build_meal_trace_case("01010110", "A")
        self.assertEqual(a1["last_2"], a2["last_2"])
        self.assertEqual(a1["last_3_balances"], a2["last_3_balances"])
        self.assertEqual((a1["final_h"], a2["final_h"]), (0, -28))

        # All five interventions (reset, exchange, ablation, perturbation, restoration) pass.
        # Note: 01010110 has arm B at the exact h=0 sign boundary, so -1 perturbation flips its winner.
        for order, inter in payload["interventions"].items():
            for check_name in (
                "factual_winners_differ",
                "reset_eliminates_difference",
                "ablation_eliminates_difference",
                "exchange_transfers_winners",
                "restoration_exact",
            ):
                self.assertTrue(inter["checks"][check_name], f"{order} intervention check {check_name} failed")
            if order == "01010110":
                self.assertTrue(inter["checks"]["perturbation_boundary_sensitive"])
            else:
                self.assertTrue(inter["checks"]["perturbation_preserved_winners"])

        # Clipping stress counterexample retained explicitly.
        clip = payload["clipping_counterexample"]
        self.assertTrue(clip["diverged_due_to_clip"])
        self.assertEqual(clip["observed_clipped_h"], -1023)
        self.assertGreater(len(clip["clipped_steps"]), 0)

        # Protected reference strata and lost useful mutation preserved.
        lineage = payload["lineage_audit"]
        protected_strata = {row["stratum"] for row in lineage["protected_reference"]}
        self.assertEqual(protected_strata, {"ordinary", "low_ranked", "extinct"})
        self.assertEqual(len(lineage["lost_useful_mutations"]), 1)
        self.assertEqual(lineage["lost_useful_mutations"][0]["mutation_id"], "lost_parity_unit")

        # Optional consultation fallback and sealed Autopilot follow-up spec.
        self.assertEqual(payload["consultation"]["status"], "fallback_deterministic")
        followup = unseal(payload["followup_spec"], "archive-followup")
        self.assertEqual(followup["hypothesis"], "h(2k) = -18 + 8k - 14g")
        self.assertTrue(followup["requires_fresh_origins"])
        self.assertEqual(len(followup["interventions"]), 5)

    def test_optional_consultation_fallback_and_advisory_mode(self):
        def failing(_summary):
            raise RuntimeError("offline")

        def authority_grab(_summary):
            return {"execution_authority": True, "notes": ["bad"]}

        def advisory(_summary):
            return {"execution_authority": False, "notes": ["check stock-matched tape"]}

        base = unseal(ai.investigate_donor_169945(consultant=None), "archive-investigation")
        fail_res = unseal(ai.investigate_donor_169945(consultant=failing), "archive-investigation")
        grab_res = unseal(ai.investigate_donor_169945(consultant=authority_grab), "archive-investigation")
        adv_res = unseal(ai.investigate_donor_169945(consultant=advisory), "archive-investigation")

        self.assertEqual(fail_res["closed_form"], base["closed_form"])
        self.assertEqual(fail_res["consultation"]["status"], "fallback_deterministic")
        self.assertEqual(grab_res["consultation"]["status"], "fallback_deterministic")
        self.assertEqual(adv_res["consultation"]["status"], "advisory_only")
        self.assertEqual(adv_res["consultation"]["advice"]["notes"], ["check stock-matched tape"])

    def test_anomaly_detection_and_classification_boundaries(self):
        rows = [{"id": f"r{i}", "metric": 10} for i in range(8)] + [{"id": "out", "metric": 99}]
        out = ai.detect_anomalies(rows, "metric")
        self.assertEqual([r["id"] for r in out["flagged"]], ["out"])

        self.assertEqual(
            ai.classify_finding(
                train_exact=True,
                unseen_exact=False,
                symbolic_verified=False,
                interventions_causal=False,
                bounded_approximation=False,
                counterexample_count=2,
            ),
            "falsified_hypothesis",
        )
        self.assertEqual(
            ai.classify_finding(
                train_exact=False,
                unseen_exact=False,
                symbolic_verified=False,
                interventions_causal=False,
                bounded_approximation=True,
                counterexample_count=1,
            ),
            "approximation",
        )
        self.assertEqual(
            ai.classify_finding(
                train_exact=True,
                unseen_exact=True,
                symbolic_verified=False,
                interventions_causal=True,
                bounded_approximation=False,
                counterexample_count=0,
            ),
            "causal_mechanism",
        )
        self.assertEqual(
            ai.classify_finding(
                train_exact=True,
                unseen_exact=True,
                symbolic_verified=False,
                interventions_causal=False,
                bounded_approximation=False,
                counterexample_count=0,
            ),
            "association",
        )

    def test_interventions_do_not_mutate_inputs(self):
        silent = [251, -348, -297, -541, -244, 19, -191]
        snap = copy.deepcopy(silent)
        res = ai.run_interventions(silent, 0, -28)
        self.assertEqual(silent, snap)
        self.assertTrue(res["checks"]["restoration_exact"])
        self.assertTrue(res["checks"]["reset_eliminates_difference"])
        self.assertTrue(res["checks"]["ablation_eliminates_difference"])

    def test_receipts_file_exists_and_determinism(self):
        self.assertTrue(Path(ai.FEASIBILITY_RECEIPTS).is_file())
        first = ai.investigate_donor_169945()
        second = ai.investigate_donor_169945()
        self.assertEqual(first["sha256"], second["sha256"])


if __name__ == "__main__":
    unittest.main()
