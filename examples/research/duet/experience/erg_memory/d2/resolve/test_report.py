"""Offline tests for the historical three-arm duration comparison."""
import unittest

from . import report as r


class DurationTests(unittest.TestCase):
    def test_triangle(self):
        self.assertEqual(r.triangle(270, 250, 240), {'F': 140, 'RF': 130, 'LF': 110})
        for sums in ((270, 250, 241), (4, 6, 12)):
            with self.assertRaises(ValueError):
                r.triangle(*sums)

    def test_empty_and_tied_groups_stay_in_scope(self):
        zero = dict(last=640, entered=130, F_minus_LF=4, RF_minus_LF=1, RF_minus_F=-3)
        end = dict(zero, last=678)
        empty = r.interval(zero, end)
        self.assertEqual((empty['early'], empty['entered']), (38, 0))
        with self.assertRaises(ValueError):
            r.interval(zero, dict(end, F_minus_LF=5, RF_minus_F=-4))
        groups = [empty] + [dict(assigned=38, F_minus_LF=1, RF_minus_LF=x) for x in (4, 1, -3)]
        scores = r.score(groups)
        self.assertEqual(scores['F_minus_LF'], {'positive_groups': 3, 'passes': True})
        self.assertEqual(scores['RF_minus_LF'], {'positive_groups': 2, 'passes': False})

    def test_bounds_and_impossible_work(self):
        b = r.bounds(46, 3, 40766, 5040)
        self.assertEqual(b['ordinary_minus_substitution'], [-2431, 40766])
        self.assertEqual(b['withdrawal_minus_substitution'], [2609, 45806])
        self.assertEqual(r.bounds(2, 2, 100, 0)['ordinary_minus_substitution'], [0, 0])
        with self.assertRaises(ValueError):
            r.bounds(2, 2, 100, 1)
        with self.assertRaises(ValueError):
            r.shift_range(38, 1, {'F': 0, 'RF': 14400}, {'F': 0, 'RF': 0})

    def test_archived_anchor(self):
        data = r.v.verify(r.HERE)
        anchor = {'p640br': data['p640br']}
        r.verify(anchor, True)
        start, _, _ = r.anchor(r.v.verify(r.parts.d.HERE), anchor)
        self.assertEqual(start['F_minus_LF'], 120676)
        self.assertEqual(start['RF_minus_F'], -11950)
        plan, rec = anchor['p640br']
        plan['arms'].reverse()
        with self.assertRaises(ValueError):
            r.verify(anchor, True)
        with self.assertRaises(ValueError):
            r.v.check(plan, rec)

    def test_archived_results(self):
        # During acquisition the first panel is a separate review gate.
        complete = (r.HERE/'results.json').is_file()
        observed = r.report(anchor_only=not complete)
        self.assertEqual(observed['group']['RF_minus_F'], -8124)
        pooled = observed['retrospective']['pooled_RF']
        self.assertEqual((pooled['triple_failures'], pooled['withdrawal_minus_ordinary']), (72, -3084))
        self.assertEqual(pooled['withdrawal_minus_substitution'], [1536, 44733])
        if complete:
            self.assertEqual(observed, r.v.read(r.HERE/'results.json'))
            self.assertEqual(observed['usage']['assignments'], 14168)
            self.assertEqual([x['last'] for x in observed['blocks']], [678, 716, 754, 792])
