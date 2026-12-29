import unittest

from . import recovery as r


class Recovery(unittest.TestCase):
    def test_sides(self):
        archive = dict(first_child=3, donors=[[5, 2], [4, 6], [9, 8]])
        self.assertEqual(r.ancestry(10, archive), [10, 9, 6, 5])
        self.assertEqual(r.ancestry(11, archive), [11, 8, 4])
        archive['donors'][1][1] = 9
        with self.assertRaises(ValueError):
            r.ancestry(10, archive)

    def test_timing(self):
        # The previous holder can outlive a donation but the returning copy has moved.
        ages = {3: 4, 2: 2, 1: 0}
        self.assertEqual(r.holder([6, 5, 2], 1, ages, {}), 2)
        self.assertEqual(r.holder([6, 5, 2], 2, ages, {}), 5)
        self.assertEqual(r.holder([6, 5, 2], 4, ages, {2: 4}), 6)
        with self.assertRaises(ValueError):
            r.holder([6, 5, 2], 3, ages, {2: 3})
