"""Check the capacity and anonymous deletion witnesses."""
import unittest

from . import sensitivity as s


class Deletion(unittest.TestCase):
    def test_cross_block_and_doubly_touched(self):
        # The second index participates twice. Matching within each block misses both keys.
        self.assertEqual(s.capacity([(1, 2), (2, 3), (3, 4), (5, 6)], (0, 1, 2, 4)), (2, [1, 1, 1]))

    def test_padding_and_direction(self):
        rows = [([3, 2], 2, [])]
        self.assertEqual(s.check_deletion(rows, [2], 0, 3), 3)
        self.assertEqual(s.check_deletion(rows, [5], 1, 2), -2)
        for size in (1, 5):
            with self.assertRaisesRegex(ValueError, 'opposing wins'):
                s.check_deletion(rows, [size], 0, 3)
        with self.assertRaisesRegex(ValueError, 'maximizing'):
            s.check_deletion(rows, [2], 0, 4)

    def test_endpoints(self):
        result = s.report()
        self.assertEqual(result['remaining'], 8023)
        self.assertEqual([result[k]['gap'] for k in ('lower', 'upper')], [-83, 117])
        self.assertEqual(result['retained_lower'], [7, 19, 17])
