"""Check the pilot interval endpoints against the original four panel sums."""
import unittest

from . import run as r

# Aggregate feasibility examples only. No assignment to individual origins.
# First three columns are development B,C,F. The rest are challenge totals.
ARMS = 'B LB XB C LC WC RC XC F LF XF WF RF'.split()
CASES = {
    'B': [(440600,438283,403231, 14406,76957,14406, 44008,8,43204,43204,43204, 7,7,14406,60203,60203),
          (440600,438283,403231, 91356,7,14406, 44008,8,43204,43204,43204, 7,7,14406,60203,60203)],
    'C': [(449172,433997,403231, 70730,7,14406, 43204,13670,43204,43204,46686, 7,7,14406,60203,60203),
          (449172,433997,403231, 57067,7,14406, 56867,7,43204,43204,60349, 7,7,14406,60203,60203)],
    'F': [(440600,438283,403231, 91356,7,14406, 44008,8,43204,43204,43204, 7,100800,14406,7,19606),
          (440600,438283,403231, 14406,7,14406, 44008,8,43204,43204,43204, 76957,7,14406,60203,60203)]}
COUNTER = (440600,403231,403231, 100800,26419,14406, 43204,100800,48372,43204,77452, 7,7,14406,60203,60203)


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = r.evidence()
        cls.results = r.report(cls.inputs)

    def verify_case(self, row, reuse):
        pilot, full, logical, savings = self.inputs
        dev = row[:3]
        challenge = dict(zip(ARMS, row[3:], strict=True))
        total = {}
        for key, rule in r.s.keys.items():
            n = pilot.entry[rule[0]]
            d = dev[rule[0]]
            self.assertTrue(n*r.v.PREFIX + pilot.size-n <= d <= pilot.size*r.v.PREFIX)
            low = n + pilot.alive[rule]*r.s.CAP
            self.assertTrue(low <= challenge[key] <= n*r.v.CHALLENGE)
            total[key] = d + challenge[key]
        for name, labels in r.PANELS.items():
            arms = labels.split()
            self.assertEqual(sum(total[k] for k in arms), logical[name])
            if reuse:
                modes = {r.s.keys[k][0] for k in arms}
                min_physical = sum(dev[i] for i in modes) + sum(challenge[k] for k in arms)
                self.assertLessEqual(min_physical, logical[name]-savings[name])
        first = r.s.project(pilot, {r.s.keys[k]:z for k,z in total.items()})
        r.s.subtract(full, first)  # Known six arms also leave feasible residual work.
        return challenge

    def test_endpoints(self):
        for mode, examples in CASES.items():
            for i, example in enumerate(examples):
                x = self.verify_case(example, True)
                bounds = self.results['modes'][mode]['with_reuse']['first38']['ticks']
                self.assertEqual(x[mode]-x['L'+mode], bounds[i])

    def test_logical_sums_alone_admit_negative_copy(self):
        x = self.verify_case(COUNTER, False)
        self.assertLess(x['C'], x['LC'])
        with self.assertRaises(AssertionError):
            self.verify_case(COUNTER, True)

    def test_complements(self):
        for row in self.results['modes'].values():
            for label in ('margins','with_reuse'):
                a, b = [row[label][part] for part in ('first38','next754')]
                self.assertEqual(a['ticks'], [row['total792']-v for v in reversed(b['ticks'])])
                for part in (a, b):
                    low, high = part['failed_both_ticks']
                    self.assertTrue(low <= 0 <= high)

    def test_receipt(self):
        self.assertEqual(self.results, r.v.read(r.HERE/'results.json'))


if __name__ == '__main__':
    unittest.main()
