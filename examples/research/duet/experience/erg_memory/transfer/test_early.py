"""Small independent checks on the two disjoint post-pilot blocks."""
from collections import Counter
import unittest

if __package__:
    from . import early as e
else:
    import early as e


class Early(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = e.a.v.verify()
        cls.first, cls.second = e.blocks(cls.data)

    def test_pilot_and_histogram(self):
        counts, _ = e.prefix(self.data, 38)
        self.assertEqual(e.identify(counts), {0: 35, 210: 2, 251: 1})
        table = e.identify(self.first)
        self.assertEqual((len(table), sum(table.values()), table[0]), (15, 754, 717))
        self.assertEqual(e.totals(table), self.first)
        self.assertEqual({i: table.get(i, 0) for i in e.BITS if table.get(i)},
                         {e.F: 1, e.XC: 2, e.XF: 2})

    def test_change_in_direction(self):
        result = e.report(self.data)
        self.assertEqual(result['first_754'], (5, 2))
        self.assertEqual(result['single_exchange'], 4)
        later = result['next_1256']
        self.assertEqual(len(later), 10)
        self.assertEqual({x - y for x, y in later}, {-3, -2})
        self.assertEqual({x + y for x, y in later}, set(range(3, 13)))

    def test_six_arms_alone_allow_no_ordinary_only(self):
        # Drop the four withdrawal bits. Two swaps leave all six margins
        # and 15 intersections unchanged but alter both directional counts.
        six = Counter()
        for pattern, n in e.identify(self.first).items():
            six[pattern & 63] += n
        altered = six.copy()
        altered.subtract([2, 9, 16, 27, 4, 18, 32, 54])
        altered.update([0, 11, 18, 25, 0, 22, 36, 50])
        self.assertEqual(e.totals(altered), e.totals(six))
        self.assertEqual((e.contrast(six), e.contrast(altered)), ((5, 2), (3, 0)))

    def test_does_not_invent_unique_second_table(self):
        with self.assertRaisesRegex(ValueError, 'do not resolve'):
            e.identify(self.second)

    def test_requires_inclusion_and_witness(self):
        for key, message in [(e.XB | e.XF, 'blank inclusions'),
                             (e.WC | e.RC, 'witness misses observations')]:
            changed = self.second.copy()
            changed[key] += 1
            with self.assertRaisesRegex(ValueError, message):
                e.later_pairs(changed)

    def test_negative_frequency(self):
        with self.assertRaisesRegex(ValueError, 'invalid pattern'):
            e.totals({0: 755, e.XC: -1})


if __name__ == '__main__':
    unittest.main()
