"""Small exact comparisons, classifier ties and transfer controls."""
from itertools import product
import json
import unittest

from . import models as m, run as r


def enumerate_trees(sample, depth):
    """Enumerate all pure-leaf solutions in tie-break order, without memoization."""
    labels = {y for _, y in sample}
    if len(labels) == 1:
        yield labels.pop()
    elif depth:
        for index in range(len(sample[0][0])):
            values = sorted({x[index] for x, _ in sample})
            for a, b in zip(values, values[1:]):
                left = [(x,y) for x,y in sample if x[index] <= a]
                right = [(x,y) for x,y in sample if x[index] >= b]
                for t in enumerate_trees(left, depth-1):
                    for u in enumerate_trees(right, depth-1):
                        yield index, a+b, t, u


class TreeTests(unittest.TestCase):
    def test_exact_cost_and_ties(self):
        points = [(-2, 1), (2, 0), (0, 3), (0, 0), (4, 4)]
        for y in product((-1, 1), repeat=len(points)):
            for depth in (1, 2, 4):
                candidates = enumerate_trees(list(zip(points, y)), depth)
                self.assertEqual(m.tree_fit(points, y, depth),
                                 min(candidates, key=lambda t: m.tree_size(t)[1], default=None))

    def test_midpoint_exact_and_lowest_row(self):
        root = m.tree_fit([(-3, 0), (1, 2), (1, 2)], (1, -1, -1), 2)
        self.assertEqual(root, (0, -2, 1, -1))
        self.assertEqual(m.tree_vote(root, (-1, 2)), 1)
        self.assertEqual(m.tree_vote(root, (0, 0)), -1)
        self.assertIsNone(m.tree_fit([(-1,), (-1,)], (1, -1), 1))

    def test_shallow_first_even_when_deep_ties(self):
        points, y = [(0,), (1,), (2,), (3,)], (-1, 1, -1, 1)
        rules, proof = m.fit(points, y)
        self.assertEqual(proof[0], 'cancellation')
        self.assertEqual(m.tree_size(rules['tree']), (2, 4))
        self.assertEqual(m.tree_size(m.tree_fit(points, y, 3)), (3, 4))

    def test_fallback_bound(self):
        p = [(i,) for i in range(16)]
        rules, _ = m.fit(p, (-1, 1)*8)
        self.assertEqual(m.tree_size(rules['tree']), (15, 16))
        self.assertNotIn('quadratic', rules)


class DecoderTests(unittest.TestCase):
    def test_quadratic_xor(self):
        self.assertEqual(m.expand((-1, 2, 3)), (-1, 2, 3, 1, -2, -3, 4, 6, 9))
        p, y = list(product((0,1), repeat=2)), (-1, 1, 1, -1)
        self.assertEqual(m.separator.solve(p, y)[0], 'cancellation')
        rules, proof = m.fit(p, y)
        self.assertEqual(proof[0], 'plane')
        self.assertEqual(tuple(m.vote('quadratic', rules['quadratic'], x) for x in p), y)
        self.assertEqual(m.vote('quadratic', (0,1,0), (0,)), 0)

    def test_equal_distance(self):
        samples = (((1,), -1), ((-1,), 1), ((-1,), 1))
        self.assertEqual(m.nearest(samples, (0,)), 0)
        self.assertEqual(m.nearest(samples[1:], (0,)), 1)
        self.assertEqual(m.nearest(samples, (1,)), -1)

    def test_pooling_holdouts(self):
        y = r.earlier.LABEL[:8]
        original = [(v,) for v in y*2]
        a, b = [(2*v,) for v in y], [(-2*v,) for v in y]
        tests = (a, b, original[:8], original[:8])
        possible = r.possible(original, tests)
        self.assertTrue(possible['gap_5'] and possible['gap_8'] and possible['both_amplitudes'])
        self.assertFalse(possible['both_gaps'] or possible['all_tests'])
        passed, correct = r.evaluate('tree', (0, 0, -1, 1), tests)
        self.assertEqual(correct, 24)
        self.assertTrue(passed['gap_5'] and passed['both_amplitudes'])
        self.assertFalse(passed['gap_8'] or passed['all_tests'])

    def test_aggregate(self):
        result = json.loads((r.HERE/'results.json').read_bytes())
        self.assertEqual(r.verify(result)['members'], 34215)
        result['conditions']['order']['methods']['tree']['fit']['members'] -= 1
        with self.assertRaisesRegex(ValueError, 'fitted cohort'):
            r.verify(result)


if __name__ == '__main__':
    unittest.main()
