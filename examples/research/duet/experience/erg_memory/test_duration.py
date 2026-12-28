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


def panel(name, founders=N, copies=1):
    stem = d.NAMES[founders][name]
    plan = d.verify.read(d.verify.HERE / "plans" / (stem + ".json"))
    entered = E * copies
    development = P * entered + 100 * (founders - entered)
    arms = d.DESIGNS[name]
    rows = len(arms) * founders
    control = arms[0]
    shared = dict(source_revision=d.verify.ORIGINAL, audit_state="verified_complete",
                  plan_sha256="2" * 64, native_receipt_sha256="3" * 64)
    timestamp = "2026-12-28T16:23:00Z"
    summary = dict(**shared, assigned_rows=rows, committed_rows=rows,
                   independent_founders=founders, observed_founders=founders, early_extinctions=rows-len(arms)*entered,
                   analysis_sha256=d.verify.ANALYSES[d.verify.ORIGINAL], missing_rows=0, contradictions=[],
                   truncated=False, controls=["synthetic"], limitations=["synthetic"],
                   observed_at=timestamp, snapshot_sha256="4"*64, arms=[], contrasts=[])
    for i, a in enumerate(arms):
        summary["arms"].append(dict(arm_id=a, challenge_entrants=entered, assigned_rows=founders,
                                    observed_rows=founders, early_extinctions=founders-entered, missing_rows=0,
                                    informative_controls=0 if i else entered,
                                    survived_challenge=copies * len(LIVE[a])))
        if i:
            gain = copies * len(LIVE[a] - LIVE[control])
            loss = copies * len(LIVE[control] - LIVE[a])
            summary["contrasts"].append(dict(
                comparison_id=f"contrast-{i}", control_arm=control, treatment_arm=a, unit="founder",
                planned_pairs=founders, complete_pairs=founders, excluded_pairs=0, negative_pairs=loss,
                positive_pairs=gain, informative_pairs=gain+loss, tied_pairs=founders-gain-loss,
                effect=(gain-loss)/founders, uncertainty=None))
    logical = len(arms) * development + copies * sum(TIMES[a] for a in arms)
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


def hold(record):
    del record["summary"], record["export_sha256"]
    record.update(state="held", audit_state="not_started", terminal_reason="test_hold",
                  native_receipt_sha256=None)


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
        self.assertNotIn("copy_minus_lag3", incomplete["differences"])
        self.assertFalse(d.analyze(mixed)["missing"])
        mixed["mark_lag792"] = self.panels["mark_lag"]
        with self.assertRaisesRegex(ValueError, "unexpected duration design"):
            d.analyze(mixed, 792)

    def test_structural_panel_cross_checks_the_three_pairs(self):
        names = ("intact_lag", "mark_lag", "mark_intact", "structure8192")
        group = {k: self.panels[k] for k in names}
        # Only the sum of row removal and exchange is known until
        # at least one of the separate structural arms is measured.
        self.assertEqual(set(d.analyze(group)["arm_logical_ticks"]), {d.C, d.W, d.L})
        group["row_lag"] = self.panels["row_lag"]
        self.assertEqual(d.analyze(group)["arm_logical_ticks"],
                         {a: DEVELOPMENT + t for a, t in TIMES.items()})
        work = {k: p[1]["performance"]["logical_world_ticks"] for k, p in self.panels.items()}
        work["structure8192"] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent logical sums"):
            d.identify(work)

    def test_outer_bounds_without_structural_pairs(self):
        keep = ("copy8192", "intact_lag", "mark_lag", "mark_intact")
        r = d.analyze({k: self.panels[k] for k in keep})
        b = r["structural_bounds"]
        self.assertEqual(b["combined_extra_ticks"], TIMES[d.R]+TIMES[d.X]-2*TIMES[d.L])
        for a in (d.R, d.X):
            key = a + "_minus_lag3"
            self.assertNotIn(key, r["differences"])
            self.assertLessEqual(b[key][0], TIMES[a]-TIMES[d.L])
            self.assertGreaterEqual(b[key][1], TIMES[a]-TIMES[d.L])
        with self.assertRaisesRegex(ValueError, "impossible structural"):
            d.structural_bounds(0, r["arm_logical_ticks"], E,
                                {k: len(v) for k, v in LIVE.items()}, DEVELOPMENT)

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
        hold(self.panels["mark_lag"][1])
        out = d.analyze({k: self.panels[k] for k in ("mark_lag", "mark_intact")})
        self.assertEqual(out["held"], ["mark_lag"])
        self.assertIn("mark_lag", out["missing"])
        self.assertFalse(out["differences"])

    def test_held_five_arm_work_excluded_from_triangle(self):
        hold(self.panels["copy8192"][1])
        triangle = {k: self.panels[k] for k in ("copy8192", "mark_lag", "mark_intact", "intact_lag")}
        out = d.analyze(triangle)
        self.assertEqual(out["held"], ["copy8192"])
        self.assertNotIn("copy8192", out["logical_work"])
        self.assertEqual(out["arm_logical_ticks"], {a: DEVELOPMENT+TIMES[a] for a in (d.C, d.L, d.W)})
        self.assertEqual(len(out["differences"]), 3)
        for a in (d.C, d.W):
            item = out["differences"][a + "_minus_lag3"]
            self.assertEqual(item["ticks"], TIMES[a] - TIMES[d.L])
            self.assertEqual(item["left_only_survivors"], len(LIVE[a] - LIVE[d.L]))
        self.assertEqual(len(d.analyze(self.panels)["differences"]), 10)

    def test_other_two_sides_of_triangle(self):
        for name, a, b in (("mark_lag", d.C, d.W), ("mark_intact", d.W, d.L)):
            out = d.analyze({k: self.panels[k] for k in (name, "intact_lag")})
            label = a + "_minus_" + b
            self.assertEqual(list(out["differences"]), [label])
            self.assertEqual(out["differences"][label]["ticks"], TIMES[a] - TIMES[b])
            self.assertFalse(out["arm_logical_ticks"])

    def test_triangle_integrality_and_redundant_sum(self):
        triangle = {"intact_lag": 10, "mark_lag": 10, "mark_intact": 11}
        with self.assertRaisesRegex(ValueError, "nonintegral"):
            d.solve(triangle)
        triangle["mark_intact"] = 22
        with self.assertRaisesRegex(ValueError, "negative"):
            d.solve(triangle)
        perf = self.panels["copy8192"][1]["performance"]
        perf["logical_world_ticks"] += 1
        perf["logical_ticks_per_active_batch_second"] += 1
        with self.assertRaisesRegex(ValueError, "inconsistent logical sums"):
            d.analyze(self.panels)

    def test_inconsistent_pair_cells(self):
        # Margins and each pair fit separately, but three disjoint survivors
        # cannot fit within two entrants.
        counts = {d.C: 1, d.L: 1, d.W: 1}
        pairs = {(d.C, d.L): (1, 1), (d.C, d.W): (1, 1), (d.L, d.W): (1, 1)}
        with self.assertRaisesRegex(ValueError, "three-arm"):
            d.check_pairs(2, counts, pairs)
        with self.assertRaisesRegex(ValueError, "paired cells"):
            d.check_pairs(2, counts, {(d.C, d.L): (-1, -1)})

    def test_suffix_matched_complete_sums(self):
        mixed = {name: panel(name, copies=2) for name in ("intact_lag", "mark_lag", "mark_intact")}
        mixed.update({stem: panel(name, 792) for name, stem in d.NAMES[792].items()})
        out = d.analyze(mixed, 7400)
        self.assertEqual((out["founders"], out["entrants"]), (7400, E))
        self.assertIn("intact_lag", out["derived_sums"])
        self.assertEqual(set(out["logical_work"]), {"mark_lag", "mark_intact"})
        self.assertEqual(len(out["differences"]), 3)
        for a in (d.C, d.W):
            item = out["differences"][a + "_minus_lag3"]
            self.assertEqual(item["per_assigned"], (TIMES[a] - TIMES[d.L])/7400)
            self.assertEqual(item["per_entrant"], (TIMES[a] - TIMES[d.L])/E)
            self.assertEqual(item["left_only_survivors"], len(LIVE[a] - LIVE[d.L]))
        hold(mixed["row_lag792"][1])
        partial = d.analyze(mixed, 7400)
        self.assertEqual(list(partial["differences"]), ["copy_minus_lag3"])
        hold(mixed["mark_lag792"][1])
        self.assertFalse(d.analyze(mixed, 7400)["differences"])

    def test_suffix_needs_matched_engine_and_feasible_work(self):
        self.assertFalse(d.analyze(self.panels, 7400)["differences"])
        p, r = panel("mark_lag", 792)
        mixed = {"mark_lag": self.panels["mark_lag"], "mark_lag792": (p, r)}
        self.assertEqual(d.analyze(mixed, 7400)["entrants"], 0)
        # With no entrants the suffix logical pair sum must be even.
        r["performance"]["logical_world_ticks"] += 1
        r["performance"]["logical_ticks_per_active_batch_second"] += 1
        with self.assertRaisesRegex(ValueError, "common development"):
            d.analyze(mixed, 7400)
        p["engine_sha256"] = r["engine_sha256"] = "6" * 64
        with self.assertRaisesRegex(ValueError, "incompatible cohort engines"):
            d.analyze(mixed, 7400)

    def test_suffix_can_match_survival_without_matching_duration(self):
        mixed = {"intact_lag": panel("intact_lag", copies=2), "copy792": panel("copy8192", 792)}
        out = d.analyze(mixed, 7400)
        self.assertEqual(out["lag_survival"][d.C]["losses_on_substitution"], 2)
        self.assertFalse(out["differences"])
        self.assertFalse(out["logical_work"])

    def test_suffix_checks_paired_cells(self):
        p, r = panel("mark_lag", 792)
        # Both sets of margins are correct, but the prefix has an extra
        # joint survivor. That cell would be negative in the suffix.
        r["summary"]["contrasts"][0].update(negative_pairs=1, positive_pairs=0,
                                             informative_pairs=1, tied_pairs=791)
        with self.assertRaisesRegex(ValueError, "paired cells"):
            d.analyze({"mark_lag": self.panels["mark_lag"], "mark_lag792": (p, r)}, 7400)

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
        with self.assertRaisesRegex(ValueError, "joint-failure"):
            d.contrast(H, 2, 1, 1, None)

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
