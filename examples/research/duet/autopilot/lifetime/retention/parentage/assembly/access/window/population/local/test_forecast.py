"""Controls for forward ranking, risk eligibility and ties."""
from unittest import TestCase
from . import forecast as f


class RankTest(TestCase):
    def test_distance_wrap_and_cross_counts(self):
        for i in range(1024):
            self.assertEqual(f.lattice(i, i), 0)
            self.assertEqual(sorted(f.lattice(i, j) for j in f.r.fam.neighbors(i)), [1]*4)
        self.assertEqual(f.lattice(0, 528), 32)
        self.assertEqual(f.scores([0,31], [1,32,17], 8), (6,4,2,-1,8))

    def test_snapshot_uses_only_previous_boundaries(self):
        pairs = {1: ('a', 'a'), 2: ('b', 'c'), 3: ('d', 'd')}
        rows = [(0,1,0), (1,2,1), (2,3,2)]
        entry = {('a','d')}
        last = {('a','a'): 7, ('a','b'): 7, ('a','c'): 9, ('a','d'): 7, ('a','e'): 8}
        self.assertEqual(f.snapshot(pairs, rows, entry, last, 10), {('a','b'):(1,1,1,-1,7)})

    def test_pooled_direction_and_half_credit(self):
        p = ((1,1,0,-4,8), True)
        q = ((2,0,0,-6,9), False)
        result = f.summarize([[p, q, q], [p, (p[0], False)], [p], []])
        self.assertEqual(result['comparisons'], 3)
        self.assertEqual(result['informative'], 2)
        self.assertEqual(result['cross'], [[0,0,2],[0,1,0],[0,0,0]])
        self.assertEqual(result['scores']['adjacent']['pooled'], .5)
        self.assertEqual(result['scores']['near']['equal_windows'], .75)
        self.assertEqual(result['near_gain'], round(2/3,6))
        self.assertTrue(result['threshold'])
        self.assertFalse(f.summarize([[q, (q[0],True)]])['threshold'])
        self.assertIsNone(f.summarize([[p], [q]])['near_gain'])

    def test_window_boundary(self):
        cases = {i: [(False, (1,1,1,-1,1), i+119), (True, (2,0,0,-6,1), i+120)]
                 for i in range(f.h.START+1, f.h.STOP+1, 120)}
        result = f.evaluate(cases, 120)
        self.assertEqual(result['all']['all'], dict(cases=240, hits=120))
        self.assertEqual(result['without_longest']['informative'], 0)
        self.assertEqual(result['all']['near_gain'], 1.0)
