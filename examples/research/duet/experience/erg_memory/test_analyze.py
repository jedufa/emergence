"""Small exact checks for estimates, bounds, and the known exploratory cohort."""
from itertools import combinations_with_replacement
from collections import defaultdict
import unittest

if __package__:
    from . import analyze as a, history
else:
    import analyze as a
    import history


class Analyses(unittest.TestCase):
    def test_bounds_cover_and_attain_every_small_table(self):
        # Exhaustive anonymous microdata for six origins and three binary outcomes.
        groups = defaultdict(list)
        for mask in combinations_with_replacement(range(8), 6):
            def hits(bits):
                return sum((item & bits) == bits for item in mask)
            key = tuple(hits(bits) for bits in (1, 2, 4, 3, 5, 6))
            singles = sum(x in (1, 2, 4) for x in mask)
            any_alive = sum(bool(x) for x in mask)
            groups[key].append((singles, any_alive, hits(7), singles/any_alive if any_alive else None))
        for key, outcomes in groups.items():
            r = a.joint_bounds(6, *key)
            for name, vals in zip(("exactly_one", "any", "all_three", "fraction_single"), zip(*outcomes)):
                self.assertEqual(r[name], None if None in vals else [min(vals),max(vals)])
        self.assertRaises(ValueError, a.joint_bounds, 4, 1, 1, 1, 1, 1, 0)

    def test_growth_overlap_when_margins_do_not_identify(self):
        g = a.joint_bounds(8,4,4,4,2,2,2)
        self.assertEqual(g["all_three"], [0,2])
        self.assertEqual(g["exactly_one"], [0,6])
        self.assertFalse(g["majority_identified"])

    def test_unidentified_overlap_is_not_invented(self):
        pilot = a.Cohort(38, {0:7,1:7}, {a.BLANK:1,a.COPY:3})
        larger = a.Cohort(50, {0:9,1:9}, {a.BLANK:2,a.COPY:4}, {frozenset((a.BLANK,a.COPY)):1})
        self.assertIsNone(larger.net(pilot).pair(a.BLANK,a.COPY))
        pilot.shared[frozenset((a.BLANK,a.COPY))]=1
        self.assertEqual(larger.net(pilot).pair(a.BLANK,a.COPY),
                         dict(gains=1,losses=1,retained=0,neither=10,net=0,effect_pp=0.0))

    def test_negative_prefix_must_fail(self):
        self.assertRaises(ValueError, a.Cohort(9,{0:2}).net, a.Cohort(6,{0:3}))

    def test_collision_scope(self):
        self.assertEqual(a.key_check(38,8192),dict(cross_role=66, touched=131))
        self.assertEqual(a.key_check(38,792),dict(cross_role=0, touched=0))
        self.assertEqual(a.key_check(38,793),dict(cross_role=1, touched=2))

    def test_retained_suffix_includes_both_roles_of_shared_keys(self):
        self.assertEqual(a.key_check(0, 2048), dict(cross_role=5, touched=10))
        self.assertEqual(a.key_check(792, 2048),
                         dict(cross_role=5, touched=8, touched_in_prefix=2))
        left = a.Cohort(792, {1: 161}, {a.COPY: 23, (1, 0, 4): 0})
        right = a.Cohort(2048, {1: 399}, {a.COPY: 52, (1, 0, 4): 1},
                         {frozenset((a.COPY, (1, 0, 4))): 0})
        extra = a.summarize(right.net(left), 792)
        self.assertEqual(extra["assigned"], 1256)
        pair = extra["paired"]["copy_vs_copy_lag3"]
        self.assertEqual((pair["losses"], pair["gains"]), (29, 1))

    def test_nested_exclusion_reuses_no_pilot_success(self):
        full = a.analyze(a.v.verify())["8192-38"]
        bounds = full["nested_copy_bounds"]
        self.assertEqual([x["touched"] for x in bounds["intervals"]], [12, 21, 98])
        self.assertEqual(bounds["minimum_loss_gaps"], {"withdraw": 4, "row3": 19, "exchange": 17})
        for name in bounds["minimum_loss_gaps"]:
            self.assertEqual(sum(r["retained"][name] for r in bounds["intervals"]),
                             full["paired"]["copy_vs_copy_" + name]["retained"])

    def test_incomplete_structural_coverage_does_not_identify_joint_bounds(self):
        group = a.Cohort(12, {2: 10}, {a.FRESH: 2, (2, 0, 4): 0, (2, 2, 0): 3},
                         {frozenset((a.FRESH, (2, 2, 0))): 1})
        r = a.summarize(group)["sensitivity"]["fresh"]
        self.assertEqual(r["missing_structural"], ["row3", "withdraw"])
        self.assertIsNone(r["lost_on_substitution_retained_in_all_structural"])

    def test_pilot(self):
        x = a.analyze(a.v.verify())["38"]
        self.assertEqual(x["growth"]["any"], [3,3])
        self.assertEqual(x["growth"]["exactly_one"], [2,2])
        self.assertEqual(x["paired"]["fresh_vs_fresh_exchange"]["gains"],1)
        self.assertEqual(x["sensitivity"]["copy"]["lost_on_substitution_retained_in_all_structural"], [3,3])

    def test_archived_evidence(self):
        x = history.analyze()
        self.assertEqual(x["growth"]["survivor_patterns"]["none"],486)
        self.assertEqual(x["growth"]["by_mode"]["copy"]["lost_lag3_retained_withdrawal"],8)
        self.assertEqual(x["original_field"]["lost_lag3_retained_lag4_and_exchange"],11)


if __name__ == "__main__":
    unittest.main()
