import unittest

from . import transfer as t


class Transfer(unittest.TestCase):
    def test_denominators(self):
        report = t.verify()
        self.assertEqual(report['updates'], 12495184)
        for group in report['results'].values():
            self.assertEqual((group['pairs'], group['complete'], group['passed']), (800, 100, 0))

    def test_pairing(self):
        cap = t.snapshot(False)
        plan = t.schedule(58100494, 'level')
        self.assertEqual(plan, t.schedule(plan.seed, 'threshold'))
        self.assertEqual(plan, t.schedule(plan.seed, 'cold'))
        self.assertEqual(t.assess(plan, cap)[0]['paired'], 1)
        self.assertEqual(t.assess(plan, t.snapshot(True))[0]['paired'], 0)

    def test_missing_or_changed_trial(self):
        records, checks = [list(t.decode((t.DATA/name).read_bytes()))
                           for name in ('schedules.csv', 'native.csv')]
        for delta in ({'seed': 1}, {'paired': 1}, {'gap1': 800}):
            broken = [dict(records[0], **delta)] + records[1:]
            with self.assertRaises((ValueError, AssertionError, RuntimeError)):
                t.summarize(broken, checks)
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            t.summarize(records[1:], checks)
