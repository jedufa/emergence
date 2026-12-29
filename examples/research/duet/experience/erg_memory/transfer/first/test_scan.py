"""Check the deterministic bracket independently on every possible first position."""
import unittest

from . import scan


class TestScan(unittest.TestCase):
    def test_all_positions(self):
        for size in range(39, 793):
            lo, hi, count = 38, 792, 0
            while hi-lo > 1:
                cut = (lo+hi)//2
                n = int(cut >= size)+int(cut >= size+1)
                lo, hi = scan.narrow(lo, hi, cut, n)
                count += 1
            self.assertLessEqual(count, 10)
            self.assertEqual((lo, hi), (size-1, size))

    def test_half_and_end(self):
        for d in (1, 7199, 7200, 14400):
            row = scan.amount(200000, 200000+72000+57600+d)
            self.assertEqual(row['ordinary_challenge'], d)
            self.assertEqual(row['before_half'], d < 7200)
        for d in (0, 14401):
            with self.assertRaises(ValueError):
                scan.amount(0, 72000+57600+d)

    def test_assignment(self):
        for n in (39, 415, 791):
            sets = [set(scan.v.check_plan(scan.proposal(n, option)[1]).values())
                    for option in (False, True)]
            self.assertFalse(sets[0] & sets[1])
            self.assertEqual(sets[0] | sets[1], set(scan.t.RULES.values()))
        for n in (38, 792):
            with self.assertRaises(ValueError):
                scan.proposal(n)

    def test_bracket_errors(self):
        for size, n in ((416, 1), (415, 3), (415, False)):
            with self.assertRaises(ValueError):
                scan.narrow(38, 792, size, n)

    def test_pending_attempt_is_not_a_proposal(self):
        if not (scan.HERE/'data/seek_415.json').exists():
            result, proposal = scan.audit()
            self.assertIsNone(proposal)
            self.assertEqual(result, dict(steps=[], bracket=[38,792], unreconciled=['seek_415']))
