"""Offline regression and deliberate trace corruption tests for the living probe."""
from collections import Counter
import copy
import json
import unittest

from examples.research.duet.autopilot.lifetime.ecology import run as e


class LivingProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = e.HERE / 'data'
        cls.archive = e.assignments()
        cls.rows = [json.loads(x) for x in (cls.folder/'receipts.jsonl').read_bytes().splitlines()]

    def test_receipts(self):
        result = e.verify(self.folder)
        self.assertEqual((result['origins'], result['branches'], result['fixture_steps']), (4, 48, 40))
        self.assertEqual(result['arms']['switch'], result['arms']['sham'])
        self.assertEqual(result['arms']['switch']['phases'][-1]['scheduled'], 128)

    def test_packet_design(self):
        for row in self.archive:
            a, b, _, pairs = e.schedule(row['seed'])
            self.assertNotEqual(a, b)
            self.assertEqual(len(pairs), a+b+16)
            for t in range(0, len(pairs), 8):
                self.assertEqual(Counter(pairs[t:t+8]),
                                 Counter({(x,y):2 for x in (-1,1) for y in (-1,1)}))

    def test_native_fixtures(self):
        for r in self.rows:
            controls = [e.unpack(line, 0) for line in r['fixtures']]
            self.assertEqual({d['action'] for d in controls}, set(range(7)))
            loss, gain = controls[2:4]
            self.assertEqual(loss['scores'], gain['scores'])
            self.assertEqual(loss['features'], gain['features'])
            self.assertEqual(loss['intake'], -gain['intake'])
            self.assertEqual(gain['after'] - loss['after'], 2*r['person']['uptake'])
            self.assertLessEqual(controls[4]['after'], 0)
            self.assertFalse(controls[4]['alive'])

    def test_entry_loss_is_zero_exposure(self):
        r = dict(self.rows[0], person=None, paths=[], steps=[], fixtures=[])
        traces = e.audit(r, self.archive[0])
        self.assertEqual(len(traces), 12)
        for (polarity, arm), trace in traces.items():
            row = e.measure(r['seed'], r['uid'], polarity, arm, trace)
            self.assertEqual((row['entry_loss'], row['ticks'], row['net']), (1, 0, 0))
            self.assertEqual([row[f'correct{i}'] for i in range(3)], [0]*3)

    def test_missed_and_terminal_actions(self):
        # A movement on a harmful offer is a miss. A final paid gather
        # counts as observed even when its outcome kills the agent.
        d = dict(action=1, good=0, intake=0, fee=0, before=5, after=2,
                 move=2, cue_flip=False, alive=1, remaining=10)
        terminal = dict(d, action=5, before=2, after=-5, move=0, intake=-6, alive=0)
        row = e.measure(e.KEYS[0], 1, 1, 'switch', [d, terminal])
        self.assertEqual((row['exposed0'], row['correct0'], row['exposed1']), (2, 0, 0))
        self.assertEqual((row['lost'], row['net'], row['energy_deaths']), (6, -10, 1))

    def test_corrupt_physical_records(self):
        for name in ('uid', 'age', 'tick', 'stock', 'before', 'after', 'action', 'move',
                     'fee', 'good', 'intake', 'cue', 'alive', 'hidden', 'score'):
            with self.subTest(field=name):
                r = copy.deepcopy(self.rows[0])
                i = len(e.FIELDS) if name == 'hidden' else -1 if name == 'score' else e.FIELDS.index(name)
                r['steps'][0][i] += 4 if name == 'stock' else 1
                with self.assertRaises(ValueError):
                    e.audit(r, self.archive[0])

    def test_truncated_or_revived_branches(self):
        for case in ('arm', 'revival', 'prefix', 'entry', 'fixture'):
            with self.subTest(case=case):
                r = copy.deepcopy(self.rows[0])
                if case == 'arm':
                    r['paths'].pop()
                if case == 'revival':
                    r['paths'][0]['route'].append(0)
                if case == 'prefix':
                    r['paths'][0]['route'].pop()
                if case == 'entry':
                    r['person']['bridge'][-1] += 1
                if case == 'fixture':
                    r['fixtures'][2][-7] += 1
                with self.assertRaises(ValueError):
                    e.audit(r, self.archive[0])


if __name__ == '__main__':
    unittest.main()
