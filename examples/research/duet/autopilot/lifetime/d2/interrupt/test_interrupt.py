"""Exhaustive integer controls, exposure checks and historical aggregate identities."""
import json
import unittest

from . import run as r

n, audit = r.n, r.audit


class Table(unittest.TestCase):
    def test_linear_rows(self):
        legal = 0
        for code in range(64):
            bits = f'{code:06b}'[::-1]
            accepted = True
            for state in (0, 1):
                row = bits[3*state:3*state+3]
                if row in ('010', '101'):
                    with self.assertRaises(ValueError):
                        audit.policy(code, state)
                    accepted = False
                    continue
                weights = audit.policy(code, state)
                for bit, cue in zip(row, (-1, 0, 1)):
                    scores = [32*weights[i]+16*cue*weights[i+8] for i in range(0, 112, 16)]
                    self.assertEqual(scores[0], -scores[5])
                    self.assertEqual(scores.count(max(scores)), 1)
                    self.assertEqual(scores.index(max(scores)), 5*int(bit))
            legal += accepted
        self.assertEqual(legal, 36)

    def test_feedback_codes(self):
        for code in range(4096):
            for k, bit in enumerate(f'{code:012b}'[::-1]):
                state, offset = divmod(k, 6)
                cue, gain = divmod(offset, 2)
                self.assertEqual(audit.update(code, state, cue-1, gain), int(bit))

    def test_reset_and_memoryless_control(self):
        codes = n.selection()
        full = codes['full']
        one = codes['one_step']
        self.assertEqual(full['A'], one['A'])
        for state in (0, 1):
            self.assertEqual(audit.action(full['A'], state, 0), 0)
            self.assertEqual(audit.update(full['T'], state, 0, 0), state)
            self.assertEqual(audit.update(one['T'], state, 0, 0), 0)
            for cue in (-1, 1):
                gather = audit.action(full['A'], state, cue) == 5
                for gain in range(1+gather):
                    self.assertEqual(audit.update(full['T'], state, cue, gain),
                                     audit.update(one['T'], state, cue, gain))
        d = dict(before=1, after=1, alive=1, features=[0]*16)
        self.assertEqual(audit.event(1, d, 'reset', False, full['T']), (1, 0, 1, 0, 1))
        self.assertEqual(audit.event(1, d, 'reset', True, full['T']), (1, 0, 1, 1, 0))
        self.assertEqual(audit.event(1, d, 'sham', True, full['T']), (1, 0, 1, 1, 1))
        self.assertEqual(audit.event(1, dict(d, alive=0), 'reset', True, full['T']), (1, -1, -1, 0, 1))

    def test_schedules(self):
        schedules = set()
        for row in n.e.assignments():
            for gap in n.GAPS:
                pairs = n.schedule(row['seed'], gap)
                schedules.add(tuple(pairs))
                for i in range(0, 48, 4):
                    self.assertEqual(sorted(pairs[i:i+4]), sorted(n.base.PAIRS))
                timeline = list(audit.offers(pairs, gap, 1, 'full'))
                other = list(audit.offers(pairs, gap, 1, 'scrambled'))
                self.assertEqual(len(timeline), 3*(16+gap))
                self.assertEqual(sum(a != b for a, b in zip(timeline, other)), 24)
                for k, (cue, good) in enumerate(timeline):
                    phase, i = divmod(k, 16+gap)
                    if 8 <= i < 8+gap:
                        self.assertEqual((cue, good), (0, False))
                    else:
                        self.assertEqual(good, cue == (-1 if phase == 1 else 1))
        self.assertEqual(len(schedules), 8)

    def test_death_during_pause(self):
        step = dict(alive=1, before=5, after=5, remaining=1, cue=-1, good=0, action=0,
                    intake=0, fee=0)
        steps = [step]*8+[dict(step, cue=0)]*3+[dict(step, cue=0, remaining=0, alive=0)]
        bits = [(0, 0, 0, 0, 0)]*11+[(0, -1, -1, 0, 0)]
        row = r.measure(steps, bits, 4)
        self.assertEqual((row['first0'], row['last0'], row['correct0']), (8, 0, 8))
        self.assertEqual((row['pause_deaths'], row['post_missed'], row['charged']), (1, 3, -12))
        self.assertEqual((row['interventions'], row['post_wrong'], row['survived']), (0, 0, 0))


class Physical(unittest.TestCase):
    def test_results(self):
        data = json.loads((r.HERE/'results.json').read_bytes())
        r.verify(data)
        for duration, expected in (('4', (24, 12, 12, 124)), ('12', (22, 11, 11, 107))):
            report = data['gaps'][duration]
            full, reset = (report['arms'][k] for k in ('full', 'reset'))
            one = report['paired']['one_step']
            self.assertEqual((full['post_correct'], reset['post_correct'], reset['cleared'],
                              one['delta']['net']), expected)
            self.assertEqual(full['post_correct'], full['post_reached'])
            self.assertEqual(full['pause_changes'], 0)
            self.assertEqual(full['incoming_one'], full['carried_one'])
            self.assertEqual(one, report['paired']['reset'])
            self.assertEqual(report['post_reset'][0]['better'], 4)
            self.assertEqual(one['by_copy']['net'], [8, 0, 0])
            self.assertLess(one['delta']['full_charge_only'], 0)
            self.assertTrue(report['tests']['first_after'] and report['tests']['net'])
            self.assertFalse(report['tests']['ten_points']['one_step'])
        reset['post_missed'] += 1
        with self.assertRaises(ValueError):
            r.verify(data)
