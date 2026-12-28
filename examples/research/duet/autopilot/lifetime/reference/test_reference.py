"""Check feedback timing, costs, controls and archive failures."""
from copy import deepcopy
import json
import unittest

from . import run as r


class Reference(unittest.TestCase):
    def test_delivery(self):
        step = dict(alive=1, intake=-6, before=15, after=8, action=5)
        self.assertEqual([r.update(rule, step) for rule in r.RULES],
                         [True, False, True, False, True, True])
        self.assertTrue(r.update('bin', dict(step, before=16)))
        resting = dict(step, intake=0, action=0, before=16, after=15)
        self.assertEqual([rule for rule in r.RULES if r.update(rule, resting)], ['ungated'])
        self.assertFalse(any(r.update(rule, dict(step, alive=0)) for rule in r.RULES))

    def test_recount(self):
        report = r.verify()
        self.assertEqual(report['branches'], 4*2*6*2)
        for group in report['results'].values():
            self.assertEqual(group['harvest'], group['energy'])
            self.assertEqual(group['fixed']['changes'], 0)

    def test_corruption(self):
        folder = r.HERE/'data'
        raw = json.loads((folder/'8.jsonl').read_text().splitlines()[0])
        natural = json.loads((r.e.HERE/'data/receipts.jsonl').read_text().splitlines()[0])
        archive = r.e.assignments()[0]
        for kind in ('uid', 'score', 'rule', 'missing', 'cue', 'frame'):
            with self.subTest(kind=kind):
                data = deepcopy(raw)
                if kind == 'score':
                    data['steps'][0][-2] += 1
                elif kind == 'rule':
                    data['paths'][0]['arm'] = 'fixed'
                elif kind == 'missing':
                    data['paths'][0]['route'].pop()
                elif kind == 'cue':
                    data['steps'][0][5] *= -1
                elif kind == 'frame':
                    data['frame'] = '0'*64
                else:
                    data['person']['uid'] += 1
                with self.assertRaises((ValueError, AssertionError, RuntimeError)):
                    r.audit(data, archive, natural, '8')
