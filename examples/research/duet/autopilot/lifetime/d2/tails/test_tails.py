"""Small independent controls for tail substitutions and evidence consistency."""
import json
import unittest

from . import run as r


class TailTests(unittest.TestCase):
    def test_saturated_alternation_and_old_state(self):
        genes = [0]*r.e.late.p.OFFSETS[2]
        first, second = r.e.late.p.OFFSETS[:2]
        genes[first], genes[first+9], genes[second+9] = -1, -1, 1
        self.assertEqual(list(r.isolated(genes, 2)), [0])
        self.assertEqual(r.advance([1000, 0], [100], genes), [-1023, 1000])
        self.assertEqual(r.advance([1000, 0], [100, 100], genes), [923, -1023])
        genes[second], genes[second+11] = 1, -1
        self.assertEqual(list(r.isolated(genes, 2)), [0])
        genes[second+9] = 0
        self.assertEqual(list(r.isolated(genes, 2)), [0, 1])

    def test_transplant_cannot_use_donor_tail(self):
        genes = [0]*r.e.late.p.OFFSETS[1]
        genes[0] = genes[9] = -1
        a = [dict(hidden=[20], after=12), dict(hidden=[-32], after=13), dict(hidden=[19])]
        b = [dict(hidden=[-20], after=100), dict(hidden=[-80], after=17), dict(hidden=[63])]
        self.assertEqual(r.cross(a, b, 2, 0, genes), [63])
        self.assertEqual(r.cross(a, b, 2, 2, genes), [-21])
        self.assertEqual(r.cross(a, a, 2, 2, genes), [19])

    def test_isolated_row_and_ties(self):
        motors = [[0]*6+[-1], [1]*7]
        step = dict(scores=[60]+[0]*5+[100], action=6, hidden=[-20, 1])
        altered = [30, 1]
        scores, sign, tie = r.choices(step, altered, motors)
        self.assertEqual((scores[-1], sign, tie), (-92, True, False))
        self.assertEqual(r.dissect(step, altered, motors, {0}, 0)['alternating_both'], 1)
        self.assertEqual(r.dissect(step, altered, motors, {1}, 0)['alternating_both'], 0)
        step['scores'][0] = 100
        self.assertTrue(r.choices(step, altered, motors)[-1])

    def test_receipt(self):
        report = json.loads((r.HERE/'results.json').read_bytes())
        r.validate(report)
        report['rows']['switch']['2']['total']['lost'] += 1
        with self.assertRaises(ValueError):
            r.validate(report)
