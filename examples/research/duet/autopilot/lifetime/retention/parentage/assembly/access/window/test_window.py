"""Small boundary checks. No historical replay required."""

import unittest
from . import census


class WindowTests(unittest.TestCase):
    def test_intervals(self):
        periods = census.duration(5, [0, 3, 3, 0, 2, 0])
        self.assertEqual(periods, dict(intervals=[[6, 7], [9, 9]], first=6, last=9,
                                       permanently_empty=10, temporary_gaps=1, occupied=3,
                                       peak=3, first_peak=6, entry=0, endpoint=0))
        self.assertIsNone(census.duration(5, [1])['permanently_empty'])
        self.assertEqual(census.duration(5, [0])['permanently_empty'], 5)

    def test_shared_slots_and_duplicates(self):
        # The same sequence from a shared ancestor is eligible twice if
        # different individuals hold it. Repeated alternatives count once.
        targets = {('a', 'a'), ('a', 'b')}, {('a', 'b')}
        pairs = {1: ('a', 'a'), 2: ('a', 'c'), 3: ('a', 'b'), 4: ('b', 'b')}
        rows = [([1], [], 1), ([2], [], 2), ([3], [], 3), ([4], [1, 2], 2)]
        got = census.census({1}, [3, 4], pairs, targets, {1, 3}, rows)
        self.assertEqual(got, [(1, 0, 0, 0), (1, 1, 0, 0), (2, 3, 1, 2), (1, 1, 1, 1)])

    def test_replacement_and_no_selfing(self):
        targets = {('a', 'b')}, {('a', 'b')}
        pairs = {1: ('a', 'b'), 2: ('a', 'b'), 3: ('a', 'b')}
        rows = [([1, 2], [], 2), ([3], [1, 2], 1)]
        got = census.census({1, 2}, [3], pairs, targets, {1, 2, 3}, rows)
        self.assertEqual(got, [(2, 1, 2, 1), (1, 0, 1, 0)])
        for end, hits in (([2], {1, 2, 3}), ([3], {1, 2})):
            with self.assertRaises(ValueError):
                census.census({1, 2}, end, pairs, targets, hits, rows)
