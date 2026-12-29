"""Structural reductions and independent motor checks."""
from itertools import product
import json
import unittest

from . import reduced as r

ZERO = (0,)*6
VOTE = (96, 0, 0, 0, 0, 0)


class ReductionTests(unittest.TestCase):
    def test_strip_unreachable_and_inaudible_rows(self):
        rows = ((0, (1,), VOTE), (1, (0, 1), ZERO), (1, (0, 0, 0), ZERO),
                (0, (1, -1, 0, 1), VOTE), (-1, (0, 1, 0, 1, 0), ZERO))
        kept = r.trim(rows)
        self.assertEqual(kept, ((1, (1,), ZERO), (0, (-1, 1), VOTE)))
        for word in product((-1023, 0, 12, 1023), repeat=4):
            a, b = (0,)*len(rows), (0,)*len(kept)
            for x in word:
                a = r.richer.extend(rows, a, x)
                b = r.richer.extend(kept, b, x)
                self.assertEqual(r.richer.motor(rows, a), r.richer.motor(kept, b))

    def test_first_disagreement_order(self):
        left = ((1, (0,), VOTE),)
        right = ((1, (-1,), VOTE),)
        count, result = r.search(left, right)
        self.assertEqual(count, len(r.ALPHABET)+1)
        self.assertEqual(result, ((1, 1), VOTE, ZERO))

    def test_unpruned_reader(self):
        # A nonzero sensor and a rest weight of one suppress all relative votes.
        pair = ('s', 's4343333333')
        self.assertEqual(r.dense(pair, (1, 2)), (-96,)*6)
        self.assertEqual(r.dense(pair, (1, 0)), ZERO)
        self.assertEqual(r.decision(pair, [pair]), ('certified', 1, []))

    def test_search_coverage(self):
        data = json.loads((r.HERE/'reduced.json').read_bytes())
        self.assertEqual(data['events']['all'], dict(certified=6, separated=2, open=1))
        self.assertEqual(data['searched'], 5)
        self.assertEqual(sum(d['comparisons'] for d in data['witnesses']), 4)
        self.assertTrue(all(d['prior'] != d['returning'] for d in data['witnesses']))
        self.assertEqual(data['words'], 4*(9+81+729+729+81+1)+sum(9**k for k in range(1, 6)))


if __name__ == '__main__':
    unittest.main()
