"""Small timing cases for separated donor chains and concurrent contacts."""
from types import SimpleNamespace
import unittest

from . import distance as d


class Distance(unittest.TestCase):
    def test_intervals(self):
        events = [(1, 5), (5, 1), (6, 8), (9, 0)]
        self.assertEqual(d.minimum(events, 2, 5), 5)
        self.assertEqual(d.minimum(events, 5, 9), 1)
        self.assertEqual(d.minimum(events, 6, 8), 8)
        with self.assertRaises(ValueError):
            d.minimum(events, 0, 3)

    def test_distinct_holders(self):
        record = SimpleNamespace(pairs={5: ('A', 'A'), 8: ('A', 'B')},
                                 intervals={5: (1, 4), 8: (3, 5)})
        self.assertEqual(d.holders(record)['A'], [(1, 1), (3, 2), (4, 1), (5, 0)])

    def test_separation(self):
        left = [(20, 10, 10), (6, 4, 10), (4, 0, 4)]
        right = [(21, 10, 10), (16, 8, 10), (6, 4, 8), (4, 0, 4)]
        self.assertEqual(d.shared([left, right], 2), 6)

    def test_overlapping_generations(self):
        rec = SimpleNamespace(archive={'first_child': 3, 'donors': [[2, 4], [6, 5]]},
                              intervals={1:(1, 9), 2:(1, 8), 3:(5, 7), 4:(7, 9)},
                              pairs={1:('A','A'), 2:('B','C'), 3:('A','B'), 4:('A','C')})
        a, b = d.chains(4, rec, 3, 7)
        self.assertEqual((len(a)-1, len(b)-1), (2, 1))
        self.assertEqual(d.shared([a, b], 3), 0)
