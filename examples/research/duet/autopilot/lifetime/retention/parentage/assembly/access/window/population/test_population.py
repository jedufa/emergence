import unittest

from . import run as p

h = p.h


class Population(unittest.TestCase):
    def test_adjacent(self):
        self.assertEqual(h.union([(6, 8), (1, 4), (4, 5), (2, 4), (7, 9)]), [(1, 5), (6, 9)])
        with self.assertRaises(ValueError):
            h.union([(6, 6)])

    def test_reuse(self):
        epochs = [([1], [], 1), ([2], [1], 1), ([], [2], 0), ([3], [], 1)]
        got = h.chronology({1: 'a', 2: 'a', 3: 'a'}, epochs)
        self.assertEqual(got, {'a': [(h.START, h.START+2), (h.START+3, h.STOP+1)]})

    def test_simultaneous(self):
        self.assertEqual(p.classify({1}, {2, 3}), 'all_new')
        self.assertEqual(p.classify({1, 2}, {2}), 'all_seen')
        self.assertEqual(p.classify({1, 2}, {2, 3}), 'mixed')
        with self.assertRaises(ValueError):
            p.classify(set(), {2})

    def test_gaps(self):
        stats = p.report({'a': [(h.START, h.START+1)],
                          'b': [(60000, 60001), (60057, 60100), (60405, h.STOP+1)]}, True)
        self.assertEqual(stats['gaps_56'], 2)
        self.assertEqual(stats['gaps_305'], 1)
        self.assertEqual(stats['types_gap_56'], 1)
        self.assertEqual(stats['returned_at_end'], 1)
        self.assertEqual(stats['first_return_to_end'], 0)
