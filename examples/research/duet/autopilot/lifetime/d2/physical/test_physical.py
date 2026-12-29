"""Synthetic one-bit controls and independent public receipt checks."""
import json
import unittest

from . import run as r

n, audit = r.n, r.audit


class Table(unittest.TestCase):
    def test_all_native_endpoints(self):
        for code in range(16):
            bits = f'{code:04b}'[::-1]
            for state in (0, 1):
                policy = audit.coefficients(code, state)
                for sign, x in enumerate((-16, 16)):
                    scores = [32*policy[i]+x*policy[i+8] for i in range(0, 112, 16)]
                    self.assertEqual(sorted(scores), [-32, 0, 0, 0, 0, 0, 32])
                    self.assertEqual(scores.index(32), 5*int(bits[2*state+sign]))

    def test_all_feedback_tables(self):
        for code in range(256):
            bits = f'{code:08b}'[::-1]
            for k, expected in enumerate(bits):
                state, cue, gain = map(int, f'{k:03b}')
                step = dict(alive=1, features=[0]*8+[32*cue-16], before=8, after=8+gain)
                self.assertEqual(audit.update(code, state, 'full', step), (gain, int(expected)))
                self.assertEqual(audit.update(code, state, 'frozen', step), (gain, 0))
                self.assertEqual(audit.update(code, state, 'nonpositive', step), (0, int(bits[k-k%2])))
                self.assertEqual(audit.update(code, state, 'full', dict(step, alive=0)), (-1, state))

    def test_packet_balance(self):
        selected = n.selection()
        self.assertEqual(selected['full'], dict(A=6, T=100))
        self.assertEqual(selected['additive'], dict(A=7, T=102))
        schedules = set()
        for origin in n.e.assignments():
            for name, length in (('single', 4), ('double', 8)):
                pairs = n.schedule(origin['seed'], name)
                self.assertEqual(len(pairs), 64)
                for i in range(0, 64, length):
                    self.assertEqual(sorted(pairs[i:i+length]), sorted(n.PAIRS*(length//4)))
                if length == 8:
                    self.assertEqual(pairs[::2], pairs[1::2])
                schedules.add(tuple(pairs))
        self.assertEqual(len(schedules), 8)

    def test_terminal_ledger_and_tampering(self):
        person = dict(uid=1, site=0, energy=1, health=64, hidden=[], width=0,
                      age=0, movement=1, lifespan=384, uptake=4)
        row = [n.e.ENTRY, 1, 0, 0, 0, 1, 0, 8, 5, 1, 0, 0, -4, -4, 64, 64, 0, 0]
        row += [32, -16, 0, -14, 0, 0, 0, 0, 16, 0, -16, 16, 16, 16, -16, 0]
        row += [-32, 0, 0, 0, 0, 32, 0]

        def replay(raw, state):
            lines = iter(['step '+' '.join(map(str, raw)), state])
            return audit.branch(lines, person, 'full', -1, [(1, 1)], 20, 28,
                                dict(A=6, T=100), [], 96, {})

        bits = 'bit 0 -1 0'
        totals = r.measure(replay(row, bits), 'single')
        self.assertEqual((totals['live'], totals['net'], totals['charged']), (1, -5, -6))
        self.assertEqual((totals['energy_deaths'], totals['correct1'], totals['exposed2']), (1, 0, 0))
        for index in (0, 1, 5, 6, 8, 9, 10, 12, 13, 16, -2):
            corrupt = row.copy()
            corrupt[index] += 1
            with self.assertRaises((ValueError, KeyError, AssertionError)):
                replay(corrupt, bits)
        with self.assertRaises(ValueError):
            replay(row, 'bit 0 0 1')

    def test_strict_and_ten_point_tests(self):
        gap = dict(net=1, correct1=13, correct2=12)
        gaps = {name: dict(delta=gap) for name in ('additive', 'scrambled')}
        totals = dict(last1=33, last2=32)
        self.assertEqual(r.tests(gaps, totals), dict(prediction=True, ten_points=False, final_eight=False))
        gap.update(net=0, correct2=13)
        self.assertEqual(r.tests(gaps, totals), dict(prediction=False, ten_points=True, final_eight=False))


class Physical(unittest.TestCase):
    def test_paired_results(self):
        data = json.loads((r.HERE/'results.json').read_bytes())
        r.verify(data)
        for family, expected in (('single', (114, 113, 1049, 219)),
                                 ('double', (106, 110, 1009, 252))):
            report = data['families'][family]
            row = report['arms']['full']
            self.assertTrue(report['prediction'] and report['ten_points'] and report['final_eight'])
            self.assertEqual((row['correct1'], row['correct2'], row['net'],
                              report['paired']['additive']['delta']['full_charge_only']), expected)
            self.assertEqual((row['last1'], row['last2'], row['health_deaths'], row['live']),
                             (64, 62, 2, 510))
            for arm, pair in report['paired'].items():
                self.assertEqual(pair['by_copy']['net'], [0, 0, 8] if arm == 'inverted' else [8, 0, 0])
        row['charged'] += 1
        with self.assertRaises(ValueError):
            r.verify(data)
