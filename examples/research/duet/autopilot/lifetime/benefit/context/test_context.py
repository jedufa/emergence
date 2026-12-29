"""Small algebraic controls using synthetic balances only."""
from collections import Counter
import unittest

from . import probe, run


class Context(unittest.TestCase):
    def test_constant(self):
        genes = [1] * 22
        h = probe.states(genes, [0, 0], [48]*8)
        for k in ('flat', 'reverse', 'repeat', 'cold', 'cold_flat', 'tail8'):
            self.assertEqual(h[k], h['actual'])
        self.assertEqual(h['reset'], [0, 0])
        self.assertEqual(h['tail1'], [48, 48])
        self.assertEqual(h['tail2'], [96, 144])

    def test_parity(self):
        genes = [1]+[0]*8+[-1]
        h = probe.states(genes, [3], list(range(1, 9)))
        self.assertEqual(h['flat'], [3])
        self.assertEqual(h['actual'], [7])
        self.assertEqual(h['cold'], [4])
        self.assertEqual(h['tail1'], [8])
        self.assertEqual(h['tail2'], [1])
        self.assertEqual(h['reverse'], [7])
        with self.assertRaises(ValueError):
            probe.states(genes, [3], [3]*7+[0])

    def test_readout(self):
        genes = [0]*22
        genes[3], genes[13] = -1, 2
        scores = probe.readout([2]*7, [-12, 8], genes, 96)
        self.assertEqual(scores[1], 290)
        self.assertEqual(scores.count(2), 6)

    def test_cluster(self):
        a = Counter(n=2, actual=2)
        b = Counter(n=1, reset=1)
        result = run.summarize(('32', 'both', 'first', 'flat'), {7: a, 8: b})
        self.assertEqual(result['matches_minus_misses'], 1)
        self.assertEqual(result['omit_one_min'], -1)
