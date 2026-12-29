"""Exact certificate, threshold, common-gap and shifted-input checks."""
import json
from itertools import product
import unittest

from . import run as r, separator as s


def one_row():
    cap = dict(agent='1', actual='5', factual_hidden='30', prefix='0',
               oldest_first='0 0 0 0 0 0 30', first_strand='1 0 0 0 0 0 0 1 0 -1',
               second_strand='', gain='96', native_scores='32 0 0 0 0 0 0')
    return r.Reader(cap)


class ProofTests(unittest.TestCase):
    def test_strict_plane_only(self):
        points, labels = [(3, 0), (0, 3), (0, 0), (1, 1)], (1, 1, -1, -1)
        self.assertIsNone(s.scalar(points, labels))
        kind, witness = s.solve(points, labels)
        self.assertEqual(kind, 'plane')
        self.assertTrue(all(y*s.evaluate(witness, x) > 0 for x, y in zip(points, labels)))
        with self.assertRaisesRegex(ValueError, 'nonseparating'):
            s.verify(points, labels, kind, (1, 1, -2))

    def test_exact_cancellation(self):
        points, labels = list(product((0, 1), repeat=2)), (-1, 1, 1, -1)
        self.assertEqual(s.solve(points, labels), ('cancellation', (1, 1, 1, 1)))
        with self.assertRaisesRegex(ValueError, 'uncancelled'):
            s.verify(points, labels, 'cancellation', (2, 1, 1, 1))
        with self.assertRaisesRegex(ValueError, 'invalid cancellation'):
            s.verify(points, labels, 'cancellation', (0,)*4)

    def test_all_boolean_functions_of_two_bits(self):
        points = list(product((-1, 1), repeat=2))
        failures = []
        for y in product((-1, 1), repeat=4):
            if len(set(y)) == 2 and s.solve(points, y)[0] == 'cancellation':
                failures.append(y)
        self.assertEqual(failures, [(-1, 1, 1, -1), (1, -1, -1, 1)])

    def test_pooling_creates_a_conflict(self):
        a = [(x,) for x in r.LABEL[:8]]
        b = [(-x,) for x in r.LABEL[8:]]
        self.assertTrue(r.distinct(a, r.TARGET[:8]) and r.distinct(b, r.TARGET[8:]))
        self.assertFalse(r.distinct(a+b))
        self.assertEqual(s.solve(a+b, r.LABEL)[0], 'cancellation')
        self.assertEqual(s.scalar(b, r.LABEL[8:]), (-2, 0))


class ReadoutTests(unittest.TestCase):
    def test_threshold_uses_least_passing_integer(self):
        reader = one_row()
        states = [(60 if y == 1 else 8,) for y in r.LABEL]
        rules, proof, _ = r.fit(reader, states)
        self.assertNotIn('native', rules)
        self.assertIn('raw_over_48', rules)
        self.assertEqual(proof, 'plane')
        self.assertEqual(rules['threshold'], 8)
        exhaustive = [i for i in range(1024) if all(r.hits(reader, states, 'threshold', i))]
        self.assertEqual(exhaustive, list(range(8, 60)))

    def test_queries_still_fork_and_only_outcomes_move(self):
        reader = one_row()
        cues = r.task.CUES['order']
        for gaps, outcomes in [((5, 8), (12, 84)), ((6, 7), (24, 72))]:
            points = []
            for g in gaps:
                for first, low in r.task.HISTORIES:
                    a, b = outcomes if low else outcomes[::-1]
                    tape = (*cues[first], a, 48, *cues[1-first], b) + (48,)*g
                    for query in cues:
                        points.append(r.src.advance(reader.model, reader.model.initial, tape+query))
            self.assertEqual(reader.trial(cues, gaps, outcomes), points)

    def test_aggregate(self):
        data = json.loads((r.HERE/'results.json').read_bytes())
        self.assertEqual(r.verify(data)['members'], 34215)


if __name__ == '__main__':
    unittest.main()
