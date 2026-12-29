"""Calendar, low-energy, intervention and aggregate controls."""
import unittest

from . import run as r

n, audit = r.n, r.audit


class Boundaries(unittest.TestCase):
    def test_calendar(self):
        for n_ticks in range(85):
            for period, off in n.RATES:
                scheduled = [t for t in range(n_ticks) if period and t % period == off]
                self.assertEqual(audit.cumulative(n_ticks, period, off), len(scheduled))
        for (fast, a), (slow, b) in r.directed():
            earlier = {t for t in range(84) if t % fast == a}
            later = {t for t in range(84) if slow and t % slow == b}
            self.assertTrue(later <= earlier)

    def test_prepaid_bin(self):
        self.assertEqual([audit.energy_bin(v) for v in (-1, 0, 7, 8, 32767)],
                         [-16, -16, -16, -15, 127])
        for v in (-2, 32768):
            with self.assertRaises(ValueError):
                audit.energy_bin(v)

    def synthetic(self, gather, damage=False):
        # A good gather rescues the same initial balance at which rest dies.
        fee, value, act, cue = (1, 4, 5, 1) if gather else (0, 0, 0, -1)
        amount = 1-fee-int(gather)+value
        physical = [n.e.ENTRY, 1, 0, 0, 0, cue, int(gather), 8, act, 1, fee, 0, value,
                    amount, 64, 64, 1, 0]
        features = [32, -16, 0, -14, 0, 0, 0, 0, 16*cue, 0, -16, 16, 16, 16, -16, 0]
        scores = [-32, 0, 0, 0, 0, 32, 0] if gather else [96, 0, 0, 0, 0, -96, 0]
        original = n.e.unpack(physical+features+scores, 0)
        old_bit = (0, int(gather), 0, 0, 0)
        physical[10] += 1
        physical[13] -= 1
        physical[16] = int(gather)
        if damage:
            features[1] = -17
        tape = iter(['step '+' '.join(map(str, physical+features+scores)), f'fee {fee} 1',
                     'bit 0 1 0 0 0' if gather else 'bit 0 -1 -1 0 0'])
        person = dict(width=0, energy=1, hidden=[], lifespan=384, uptake=4)
        return audit.path(tape, ([original], [old_bit]), 'full', (1, 0),
                          dict(A=12, T=1424), person, [])

    def test_native_death_order(self):
        steps, bits = self.synthetic(True)
        self.assertEqual((steps[0]['fee'], steps[0]['after'], steps[0]['alive']), (2, 2, 1))
        self.assertEqual(bits[0][1], 1)
        steps, bits = self.synthetic(False)
        self.assertEqual((steps[0]['after'], steps[0]['alive'], bits[0][1]), (0, 0, -1))
        with self.assertRaises(ValueError):
            self.synthetic(True, damage=True)

    def test_robust_price(self):
        values = {key: 1 for key in n.RATES}
        self.assertEqual(r.summarize(values)['rate'], 1)
        values[4, 3] = 0
        self.assertEqual(r.summarize(values)['rate'], 8)
        self.assertGreater(r.summarize(values)['decreases'], 0)
        values[16, 0] = -1
        self.assertEqual(r.summarize(values)['rate'], 0)
        values[0, 0] = 0
        self.assertEqual(r.summarize(values)['rate'], 'none')


class Public(unittest.TestCase):
    def test_control_and_bound(self):
        r.verify()
        totals = r.decode((r.HERE/'totals.csv').read_bytes())
        paid = [row for row in totals if row['period']]
        self.assertEqual([sum(row[key] for row in paid) for key in
                          ('live', 'extra', 'extra_blank', 'both', 'earlier_death', 'hidden_changed')],
                         [63916, 8816, 2880, 128, 0, 15240])
        self.assertEqual(min(row['min_prepaid'] for row in paid), 5)
        self.assertEqual(min(row['min_settled'] for row in paid), 5)
        reference = {(row['gap'], row['arm']): row for row in totals if not row['period']}
        for row in paid:
            base = reference[row['gap'], row['arm']]
            for key in ('correct0', 'correct1', 'correct2', 'post_correct', 'post_reached', 'survived'):
                self.assertEqual(row[key], base[key])
            self.assertEqual(row['net']+row['extra'], base['net'])

    def test_independent_fee_count(self):
        pairs = r.decode((r.HERE/'pairs.csv').read_bytes())
        free = {(q['gap'], q['body'], q['sign']): q for q in pairs if not q['period']}
        self.assertEqual((len(pairs), len(free)), (480, 16))
        for row in pairs:
            reference = free[row['gap'], row['body'], row['sign']]
            for name in ('full', 'one'):
                live = reference[name+'_live']
                due = len(range(row['offset'], live, row['period'])) if row['period'] else 0
                self.assertEqual((row[name+'_live'], row[name]), (live, reference[name]-due))
            self.assertEqual(row['equal'], reference['equal'])
            self.assertGreater(row['equal'], 0)
        summary = r.thresholds(pairs)
        self.assertFalse(any(row['decreases'] for row in summary))
        self.assertEqual([row['rate'] for row in summary if not row['body']], [1, 4, 1, 8])
