"""Offline regression and tamper tests. Run with python3 -BS test_verify.py."""
from copy import deepcopy
import unittest

if __package__:
    from . import verify as v
else:
    import verify as v


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panels = v.verify()
        cls.pilot = next((p, r) for p, r in cls.panels.values()
                         if p["founders"] == 38 and len(p["arms"]) == 13 and r["state"] == "completed")

    def setUp(self):
        self.plan, self.record = deepcopy(self.pilot)
        self.summary = self.record["summary"]

    def reject(self, key):
        with self.assertRaisesRegex(ValueError, key):
            v.check(self.plan, self.record)

    def test_exact_native_order_and_key_roles(self):
        self.assertEqual(v.native_digest(self.plan),
                         "1772fb5d994d61662ecd9dbe8624cfd39109fdc2214206b76de5df60d7f030e1")
        seeds, fields = map(set, zip(*v.keys(8192)))
        self.assertEqual((len(seeds), len(fields), len(seeds & fields)), (8192, 8192, 66))
        self.plan["arms"].reverse()
        self.reject("native_plan_sha256")

    def test_full_cohort_digest(self):
        plan = dict(self.plan, founders=8192, arms=self.plan["arms"][:5])
        self.assertEqual(v.native_digest(plan),
                         "2c3920f6e24905a9964cf6e21c64274de5c2caab93e26ff196d9cd8f9788238e")

    def test_reversed_control_and_renamed_labels(self):
        # Use the same two margins and the same underlying pairs as the pilot.
        # Reverse their order, roles and labels under a different gateway revision.
        pair = ((1, 0, 0), (1, 0, 4))
        expected = v.check(self.plan, self.record)[pair]
        p, s = self.plan, self.summary
        p.update(control_arm="base", arms=p["arms"][1::-1])
        s.update(assigned_rows=76, committed_rows=76, early_extinctions=62,
                 source_revision=v.EXPANDED, analysis_sha256=v.ANALYSES[v.EXPANDED],
                 arms=s["arms"][1::-1], contrasts=s["contrasts"][:1])
        for i, label in enumerate(("base", "outcome")):
            p["arms"][i]["arm_id"] = label
            s["arms"][i].update(arm_id=label, informative_controls=0 if i else 7)
        s["contrasts"][0].update(control_arm="base", treatment_arm="outcome",
                                positive_pairs=3, negative_pairs=0, effect=3/38)
        self.record.update(source_revision=s["source_revision"], native_plan_sha256=v.native_digest(p))
        self.record["rows"].update(assigned_rows=76, committed_rows=76, committed_batches=1)
        perf = self.record["performance"]
        perf.update(physical_world_ticks=450000, logical_world_ticks=855000,
                    physical_ticks_per_active_batch_second=round(450000 / perf["active_batch_seconds"], 1),
                    logical_ticks_per_active_batch_second=round(855000 / perf["active_batch_seconds"], 1),
                    physical_ticks_per_reported_elapsed_second=round(450000 / perf["elapsed_seconds"], 1))
        self.assertEqual(expected, v.check(p, self.record)[pair])

    def test_repeated_arm_relabelled(self):
        self.plan["arms"][2].update(self.plan["arms"][0], arm_id="another")
        self.reject("duplicate arm")

    def test_analysis_is_specific_to_the_frozen_source(self):
        self.summary["source_revision"] = self.record["source_revision"] = v.EXPANDED
        self.reject("analysis_sha256")
        self.summary["source_revision"] = self.record["source_revision"] = "0" * 40
        self.reject("unrecognized analysis revision")

    def test_receipt_must_match(self):
        self.record["native_receipt_sha256"] = "0" * 64
        self.reject("native_receipt_sha256")

    def test_source_must_match_inside_record(self):
        self.summary["source_revision"] = "1" * 40
        self.reject("source_revision")

    def test_no_provisional_or_missing_rows(self):
        self.summary["audit_state"] = "provisional"
        self.reject("audit_state")
        self.summary["audit_state"] = "verified_complete"
        self.summary["missing_rows"] = 1
        self.reject("missing_rows")

    def test_no_bool_counts(self):
        self.summary["arms"][1]["survived_challenge"] = False
        self.reject("survived_challenge")

    def test_no_duplicate_keys(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            v.unique([("state", "held"), ("state", "completed")])

    def test_changed_entrants_despite_same_early_total(self):
        a, b = self.summary["arms"][1:3]
        a["challenge_entrants"] += 1
        a["early_extinctions"] -= 1
        b["challenge_entrants"] -= 1
        b["early_extinctions"] += 1
        self.reject("shared development")

    def test_aggregate_cannot_rescue_impossible_overlap(self):
        # Both sets have size three. Four gains and four losses are impossible,
        # even though the net effect, number of pairs and both margins agree.
        c = self.summary["contrasts"][1]
        c.update(positive_pairs=4, negative_pairs=4, tied_pairs=30, informative_pairs=8)
        self.reject("negative_pairs")

    def test_zero_effect_can_hide_real_flips(self):
        old = v.check(self.plan, self.record)
        c = self.summary["contrasts"][1]
        c.update(positive_pairs=1, negative_pairs=1, tied_pairs=36, informative_pairs=2)
        new = v.check(self.plan, self.record)
        pair = ((1, 0, 0), (1, 0, 1))
        self.assertNotEqual(old[pair], new[pair])
        with self.assertRaisesRegex(ValueError, "inconsistent shared counts"):
            v.check_shared({pair: [(38, "a", old[pair]), (38, "b", new[pair])]})

    def test_prefix_and_tail_counts_never_negative(self):
        v.check_shared({"arm": [(8192, "large", (5000, 3072, 120)), (38, "small", (31, 4, 3))]})
        with self.assertRaisesRegex(ValueError, "inconsistent shared counts"):
            v.check_shared({"arm": [(8192, "large", (5000, 3190, 2)), (38, "small", (31, 4, 3))]})

    def test_effect_and_ties(self):
        c = self.summary["contrasts"][0]
        c["effect"] *= -1
        self.reject("effect")
        c["effect"] *= -1
        c["tied_pairs"] -= 1
        self.reject("tied_pairs")

    def test_false_complete(self):
        self.record["rows"]["committed_rows"] -= 1
        self.reject("committed_rows")

    def test_underreported_physical_work(self):
        perf = self.record["performance"]
        perf.update(physical_world_ticks=1,
                    physical_ticks_per_active_batch_second=round(1 / perf["active_batch_seconds"], 1),
                    physical_ticks_per_reported_elapsed_second=round(1 / perf["elapsed_seconds"], 1))
        self.reject("physical tick floor")

    def test_held_snapshot_may_include_unconfirmed_work(self):
        p, finished = deepcopy(self.panels["copy8192"])
        r = finished["prior_hold"]
        self.assertEqual(v.check(p, r), {})
        r["rows"]["in_flight_rows"] = 129
        with self.assertRaisesRegex(ValueError, "in_flight_rows"):
            v.check(p, r)

    def test_recovery_must_match_prior_plan_and_stale_counters(self):
        p, r = deepcopy(self.panels["copy8192"])
        r["prior_hold"]["plan_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "plan_sha256"):
            v.check(p, r)
        p, r = deepcopy(self.panels["intact_lag"])
        self.assertEqual(r["performance"]["active_batch_seconds"], 0)
        self.assertTrue(v.check(p, r))
        r["performance"]["eta_seconds"] = 42
        with self.assertRaisesRegex(ValueError, "eta_seconds"):
            v.check(p, r)
        del r["prior_hold"]
        with self.assertRaisesRegex(ValueError, "eta_method"):
            v.check(p, r)

    def test_repaired_version_requires_registered_analysis(self):
        self.record["source_revision"] = self.summary["source_revision"] = v.REPAIRED
        self.reject("analysis_sha256")
        self.summary["analysis_sha256"] = v.ANALYSES[v.REPAIRED]
        self.assertTrue(v.check(self.plan, self.record))

    def test_failed_attempt_cannot_vote(self):
        plan = v.read(v.HERE / "plans/wiring2048.json")
        incident = v.read(v.HERE / "attempts/wiring2048.json")
        v.check_failed(plan, incident)
        with self.assertRaisesRegex(ValueError, "failed attempt"):
            v.check_failed(plan, dict(incident, summary=self.summary))
        with self.assertRaisesRegex(ValueError, "state"):
            v.check(plan, incident)

    def test_native_recoveries_are_later_observations_of_the_same_plan(self):
        for name in ("row_lag", "wiring2048"):
            plan, actual = self.panels[name]
            previous = v.read(v.HERE / "attempts" / (name + ".json"))
            v.check_recovery(plan, previous, actual)
            for key in ("plan_sha256", "source_revision", "native_plan_sha256"):
                with self.assertRaisesRegex(ValueError, key):
                    v.check_recovery(plan, previous, dict(actual, **{key: "0" * len(actual[key])}))
            with self.assertRaisesRegex(ValueError, "out-of-order"):
                v.check_recovery(plan, previous, dict(actual, updated_at=previous["updated_at"]))
            with self.assertRaisesRegex(ValueError, "lost prefix"):
                v.check_recovery(plan, previous, dict(actual, rows=dict(actual["rows"], committed_rows=0)))

    def test_held_is_never_an_outcome(self):
        p, r = next((p, r["prior_hold"]) for p, r in self.panels.values() if "prior_hold" in r)
        self.assertEqual(v.check(p, r), {})
        with self.assertRaisesRegex(ValueError, "held attempt"):
            v.check(p, dict(r, summary=self.summary))


if __name__ == "__main__":
    unittest.main()
