import unittest

from . import paired, protocol as q


class MarginTests(unittest.TestCase):
    def test_reflection(self):
        for family in ("level", "order"):
            plan = q.schedule(12004, family)
            mirror = paired.mirror(plan)
            self.assertEqual(paired.mirror(mirror), plan)
            for i, cue in enumerate(plan.cues):
                self.assertEqual(plan.target(cue, i, "opposite"), mirror.target(cue, i, "informative"))
            scores = paired.scenario(plan)["results"]
            for kind in paired.KINDS:
                self.assertEqual(scores[kind]["screen"], kind in paired.controls.POSITIVE)
                if kind in paired.controls.POSITIVE:
                    self.assertGreaterEqual(min(scores[kind]["deltas"]["noise"]), 8)

    def test_clock_fixture(self):
        plan = q.schedule(1728834538, "order")
        result = q.evaluate(plan, 1, paired.factory(plan, "scalar-clock"))
        self.assertEqual(result["branches"]["informative"]["post"], [14, 12])
        self.assertEqual(result["branches"]["opposite"]["post"], [2, 4])
        self.assertFalse(result["screen"])

    def test_single_yoke_mismatch(self):
        plan = q.schedule(12006, "order")
        b = q.evaluate(plan, 1, paired.factory(plan, "fixed"))["branches"]
        a = dict(b, informative=b["opposite"], opposite=b["informative"], noise=dict(b["noise"], actions="0" * 64))
        with self.assertRaisesRegex(ValueError, "noise drift"):
            paired.comparison(a, b, {"fixed": [16, 16]})
