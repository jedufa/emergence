import unittest

from . import repeat


class RepeatTests(unittest.TestCase):
    def records(self):
        return [dict(screen=i < 6, net=True, passes=True,
                     deltas={k: [4, 4] for k in ("noise", "shortcut", "scrambled")}) for i in range(8)]

    def test_require_complete(self):
        with self.assertRaises(ValueError):
            repeat.assess(self.records()[1:])

    def test_all_pairs_have_weight(self):
        rows = self.records()
        rows[-1]["deltas"]["noise"][0] = -2
        self.assertTrue(repeat.assess(rows)["passed"])
        rows[-1]["deltas"]["noise"][0] = -3
        self.assertFalse(repeat.assess(rows)["passed"])

    def test_joint_screen(self):
        rows = self.records()
        rows[0]["net"] = False
        self.assertFalse(repeat.assess(rows)["passed"])
        rows[-1]["screen"] = True
        self.assertTrue(repeat.assess(rows)["passed"])
