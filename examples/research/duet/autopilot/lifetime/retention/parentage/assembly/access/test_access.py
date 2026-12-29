"""Small labelled examples for the exact contact counter."""
from collections import Counter
import unittest

from . import run as r


def make(digits):
    return 's'+''.join(str(d)*(10+2*i) for i, d in enumerate(digits))


class Masks(unittest.TestCase):
    def test_duplicates(self):
        x = make([1, 2, 3])
        self.assertEqual(r.strands((x, x), 'rows'), {x: 8})
        self.assertEqual(r.strands((x, x), 'ordinary'), {x: 2})

    def test_shared_rows(self):
        x, y = make([1, 2, 3, 5]), make([4, 5, 6])
        self.assertEqual(r.strands((x, y), 'rows'),
                         Counter(make(v) for v in [(1, 2, 3, 5), (1, 5, 3, 5), (1, 2, 6, 5),
                                 (1, 5, 6, 5), (4, 2, 3), (4, 2, 6), (4, 5, 3), (4, 5, 6)]))

    def test_one(self):
        parent = make([2]), make([3, 4, 5, 6])
        self.assertEqual(r.strands(parent, 'ordinary'), r.strands(parent, 'rows'))
        self.assertEqual(r.strands(('s', parent[1]), 'rows'), {'s': 1, parent[1]: 1})

    def test_masses(self):
        # The two contacts have very different numbers of equally likely masks.
        h = ('x', 'x')
        rows = [(2, 1, (4, 5), {'rows': (Counter({h: 2}), 4)}),
                (3, 1, (4, 5), {'rows': (Counter({('x', 'y'): 4}), 64)})]
        out = r.summarize(rows, 'rows', h, 5)
        self.assertEqual(out['mass'], [9, 16])
        self.assertEqual(out['exact_mass'], [1, 2])
        self.assertEqual(out['other_mass'], [1, 16])
        self.assertEqual(out['unique_parents'], 1)
        self.assertEqual(out['at_first_tick'], 2)

    def test_entry_distinct_people(self):
        class Mock:
            @staticmethod
            def cached(pair):
                return int(pair[0] != pair[1])
            target = ('x', 'x')
        out = r.at_entry(Mock(), [('x', 'x'), ('x', 'y'), ('z', 'z')])
        self.assertEqual((out['pairs'], out['successful_masks'], out['accessible']), (3, 2, 1))
