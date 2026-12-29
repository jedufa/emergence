"""A direct six-arm subtraction should have no hidden change of control."""
import copy
import unittest
from . import design as d, study as s


class Pilot(unittest.TestCase):
    def test_change(self):
        before = d.v.read(d.HERE.parents[1] / 'plans/intersection.json')
        after = d.plans()[d.NAME]
        s.paired(before, after)
        bad = copy.deepcopy(after)
        bad['arms'][2:4] = bad['arms'][3:1:-1]
        with self.assertRaises(ValueError):
            s.paired(before, bad)
        with self.assertRaises(ValueError):
            s.paired(before, before)

    def test_one_sided_winner(self):
        def row(n, x):
            return {'modes': {'F': dict(entered=n, failed_both=n-x, both=0, ordinary=x,
                                         substituted=0, bounded_ticks=[-10**5, 10**5])}}
        r = {'0_792': row(20, 1), '0_38': row(7, 0), '38_792': row(13, 1)}
        r['0_792']['modes']['F'].update(ticks=s.main.CAP+20, joint_failure_ticks_bounds=[20, s.main.CAP+20])
        for gain, expected in ((-15, True), (19, True), (20, False), (21, False)):
            self.assertEqual(s.solve(r, gain)['positive_lower'], expected)
        with self.assertRaises(ValueError):
            s.solve(r, 10**6)
