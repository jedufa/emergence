import json
import unittest

from . import last, payoff, run


class Inheritance(unittest.TestCase):
    def test_matched_prefix(self):
        pair = ('s', 's')
        history = [(0, 25, [0]*7), (5, 23, [0]*7)]
        self.assertEqual(run.divergence(pair, []), 0)
        self.assertEqual(run.divergence(pair, history[:1]), 0)
        self.assertEqual(run.divergence(pair, history), 2)

    def test_coverage(self):
        stats = run.verify()
        self.assertEqual((stats['overall']['members'], stats['overall']['choices']), (487, 66191))
        self.assertEqual(stats['present']['unmatched'], 0)
        self.assertEqual(stats['overall']['unmatched'], 11)
        self.assertEqual(stats['first']['position'], 381)

    def test_last_competitors(self):
        cases = last.inspect()
        self.assertEqual(json.loads((run.DATA/'last.json').read_bytes()), cases)
        self.assertEqual(len(cases), 11)
        for case in cases:
            self.assertGreater(case['margin'], 0)
            for other in case['rivals']:
                self.assertGreater(other['margin'], 0)
                self.assertNotEqual(case['actual'], other['action'])

    def test_payoffs(self):
        self.assertEqual(payoff.verify(), dict(gains=5, ties=0, losses=6, energy_difference=0))
