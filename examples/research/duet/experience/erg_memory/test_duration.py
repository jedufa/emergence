"""Synthetic aggregate accounting checks. No simulator or network required."""
from copy import deepcopy
import unittest

if __package__:
    from . import duration as d
else:
    import duration as d

N, P, H = d.N, d.P, d.H
E = 7
DEVELOPMENT = P * E + 100 * (N - E)
# Seven challenge entrants. Everyone else dies in development.
LIVE = {d.C: {0, 1, 2}, d.L: {1}, d.W: {0, 2}, d.R: {0}, d.X: {0, 2, 3}}
FAIL_TICKS = {d.C: 11000, d.L: 1, d.W: 1000, d.R: 1024, d.X: 650}
TIMES = {k: H * len(v) + (E - len(v)) * FAIL_TICKS[k] for k, v in LIVE.items()}


def panel(name, founders=N):
    stem = d.NAMES[founders][name]
    plan = d.verify.read(d.verify.HERE / "plans" / (stem + ".json"))
    development = P * E + 100 * (founders - E)
    arms = d.DESIGNS[name]
    rows = len(arms) * founders
    control = arms[0]
    shared = dict(source_revision=d.verify.ORIGINAL, audit_state="verified_complete",
                  plan_sha256="2" * 64, native_receipt_sha256="3" * 64)
    timestamp = "2026-12-28T16:23:00Z"
    summary = dict(**shared, assigned_rows=rows, committed_rows=rows,
                   independent_founders=founders, observed_founders=founders, early_extinctions=rows-len(arms)*E,
                   analysis_sha256=d.verify.ANALYSES[d.verify.ORIGINAL], missing_rows=0, contradictions=[],
                   truncated=False, controls=["synthetic"], limitations=["synthetic"],
                   observed_at=timestamp, snapshot_sha256="4"*64, arms=[], contrasts=[])
    for i, a in enumerate(arms):
        summary["arms"].append(dict(arm_id=a, challenge_entrants=E, assigned_rows=founders,
                                    observed_rows=founders, early_extinctions=founders-E, missing_rows=0,
                                    informative_controls=0 if i else E, survived_challenge=len(LIVE[a])))
        if i:
            gain, loss = len(LIVE[a]-LIVE[control]), len(LIVE[control]-LIVE[a])
            summary["contrasts"].append(dict(
                comparison_id=f"contrast-{i}", control_arm=control, treatment_arm=a, unit="founder",
                planned_pairs=founders, complete_pairs=founders, excluded_pairs=0, negative_pairs=loss,
                positive_pairs=gain, informative_pairs=gain+loss, tied_pairs=founders-gain-loss,
                effect=(gain-loss)/founders, uncertainty=None))
    logical = len(arms) * development + sum(TIMES[a] for a in arms)
    # A child split can add a second physical prefix for a founder.
    physical = logical - (len(arms)-1) * development + 100
    perf = dict(active_batch_seconds=1, elapsed_seconds=1, charged_gpu_seconds=1,
                attempted_gpu_seconds=1, failed_attempts=0, eta_method=None, eta_seconds=None,
                logical_world_ticks=logical, physical_world_ticks=physical,
                logical_ticks_per_active_batch_second=float(logical),
                physical_ticks_per_active_batch_second=float(physical),
                physical_ticks_per_reported_elapsed_second=float(physical))
    record = dict(**shared, engine_sha256=plan["engine_sha256"], state="completed",
                  rows=dict(assigned_rows=rows, committed_rows=rows,
                            in_flight_rows=0, committed_batches=(rows+127)//128),
                  performance=perf, terminal_reason=None, updated_at=timestamp,
                  native_plan_sha256=d.verify.native_digest(plan), export_sha256="5"*64, summary=summary)
    return plan, record


class DurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.all_panels = {k: panel(k) for k in d.DESIGNS}

    def setUp(self):
        self.panels = deepcopy(self.all_panels)

    def test_nested_cohorts_stay_separate(self):
        small = {stem: panel(name, 792) for name, stem in d.NAMES[792].items()}
        mixed = {**self.panels, **small}
        self.assertEqual(d.analyze(mixed), d.analyze(self.panels))
        prefix = d.analyze(mixed, 792)
        self.assertEqual(prefix, d.analyze(small, 792))
        self.assertEqual(prefix["founders"], 792)
        self.assertEqual(set(prefix["logical_work"]), set(small))
        self.assertEqual(prefix["differences"]["copy_minus_lag3"]["per_assigned"],
                         (TIMES[d.C] - TIMES[d.L]) / 792)
        del mixed["mark_lag792"]
        incomplete = d.analyze(mixed, 792)
        self.assertEqual(incomplete["missing"], ["mark_lag792"])
        self.assertFalse(incomplete["differences"])
        self.assertFalse(d.analyze(mixed)["missing"])
        mixed["mark_lag792"] = self.panels["mark_lag"]
        with self.assertRaisesRegex(ValueError, "unexpected duration design"):
            d.analyze(mixed, 792)

    def test_exact_contrasts_and_joint_failures(self):
        out = d.analyze(self.panels)
        self.assertEqual(out["arm_logical_ticks"], {a: DEVELOPMENT+t for a, t in TIMES.items()})
        self.assertEqual(len(out["differences"]), 10)
        for label, item in out["differences"].items():
            a, b = label.split("_minus_")
            self.assertEqual(item["ticks"], TIMES[a]-TIMES[b])
            self.assertEqual(item["per_entrant"], (TIMES[a]-TIMES[b])/E)
            joint = E - len(LIVE[a] | LIVE[b])
            actual = joint * (FAIL_TICKS[a] - FAIL_TICKS[b])
            low, high = item["joint_failure_ticks_bounds"]
            self.assertLessEqual(low, actual)
            self.assertLessEqual(actual, high)
        low, high = out["development_bounds"]
        self.assertLess(low, DEVELOPMENT)
        self.assertGreaterEqual(high, DEVELOPMENT)
        lag = out["differences"]["copy_minus_lag3"]
        self.assertEqual(lag["minimum_joint_failures_favoring_left"], 4)
        self.assertEqual(out["lag_survival"]["withdraw"],
                         {"losses_on_substitution": 2, "gains_on_substitution": 1})

    def test_two_panels_suffice_for_intact_difference(self):
        out = d.analyze({k: self.panels[k] for k in ("mark_lag", "mark_intact")})
        self.assertEqual(list(out["differences"]), ["copy_minus_lag3"])
        lag = out["differences"]["copy_minus_lag3"]
        self.assertEqual(lag["ticks"], TIMES[d.C]-TIMES[d.L])
        self.assertIsNone(lag["left_only_survivors"])
        self.assertFalse(out["arm_logical_ticks"])

    def test_held_or_absent_panels_never_vote(self):
        self.assertFalse(d.analyze({})["differences"])
        _, r = self.panels["mark_lag"]
        del r["summary"], r["export_sha256"]
        r.update(state="held", audit_state="not_started", terminal_reason="test_hold",
                 native_receipt_sha256=None)
        out = d.analyze(self.panels)
        self.assertEqual(out["held"], ["mark_lag"])
        self.assertEqual(out["missing"], ["mark_lag"])
        self.assertFalse(out["differences"])

    def test_inconsistent_budget_of_ticks(self):
        work = {k: r["performance"]["logical_world_ticks"] for k, (_, r) in self.panels.items()}
        physical = {k: r["performance"]["physical_world_ticks"] for k, (_, r) in self.panels.items()}
        totals = d.solve(work)
        totals[d.L] += E*H
        with self.assertRaisesRegex(ValueError, "common development"):
            d.development_bounds(E, {k: len(v) for k, v in LIVE.items()}, work, physical, totals)

    def test_joint_failure_bounds_on_both_signs(self):
        self.assertEqual(d.contrast(0, 1, 1, 0, (1, 0))["joint_failure_ticks_bounds"], [0, 0])
        self.assertEqual(d.contrast(-H, 2, 0, 1, (0, 1))["minimum_joint_failures_favoring_right"], 1)
        self.assertIsNone(d.contrast(0, 0, 0, 0, (0, 0))["per_entrant"])
        with self.assertRaisesRegex(ValueError, "joint-failure"):
            d.contrast(H, 1, 1, 0, (1, 0))

    def test_wrong_arm_code(self):
        p, r = self.panels["row_lag"]
        p["arms"][0]["intervention"] = 1
        r["native_plan_sha256"] = d.verify.native_digest(p)
        with self.assertRaisesRegex(ValueError, "wrong arm"):
            d.analyze(self.panels)

    def test_engine_mismatch(self):
        p, r = self.panels["row_lag"]
        p["engine_sha256"] = r["engine_sha256"] = "6" * 64
        with self.assertRaisesRegex(ValueError, "engine"):
            d.analyze(self.panels)


if __name__ == "__main__":
    unittest.main()
