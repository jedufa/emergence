"""Fast integer controls and public historical checks. No new trajectories."""
from collections import Counter
import json
import unittest

from . import run as r, scoring as s


class Corners(unittest.TestCase):
    def test_gather_opposite_cues_with_different_alternatives(self):
        # Rest and one move straddle the gather slope. The private vote
        # boosts one competitor and suppresses the other.
        weights = [[0]*16 for _ in range(7)]
        for w in weights:
            w[0] = -4
        weights[0][0] = weights[1][0] = -2
        weights[0][8], weights[1][8], weights[5][0] = -1, 1, 1
        motors = [[1, -1, 0, 0, 0, 0, 0]]
        f = [32]+[0]*15
        f[8] = -16
        left = dict(features=f, before=128, hidden=[1023], action=0,
                    scores=[48, -176, -128, -128, -128, 32, -128])
        right = dict(features=f, before=128, hidden=[-2], action=5,
                     scores=[-144, 16, -128, -128, -128, 32, -128])
        p, q, energy = s.readout(weights, motors, left, right)
        self.assertEqual(p, energy)
        self.assertEqual([s.winner(u) for u in (*p, *q)], [0, 5, 5, 1])
        counts = Counter()
        self.assertTrue(s.compare(counts, p, q, weights, 0, True))
        self.assertEqual(counts['gather_other_reversals'], 1)
        self.assertEqual((counts['winner_reversals'], counts['preference_reversals']), (0, 0))
        self.assertEqual(s.votes(motors, [1]), s.votes(motors, [1023]))
        with self.assertRaises(ValueError):
            s.readout(weights, motors, left, dict(right, scores=[0]*7))

    def test_tied_maximum(self):
        low = (0, -1, -1, -1, -1, 0, -1)
        high = (0, -1, -1, -1, -1, 32, -1)
        weights = [[0]*16 for _ in low]
        weights[5][8] = 1
        counts = Counter()
        self.assertEqual(s.winner(low), 0)
        self.assertFalse(s.compare(counts, (low, high), (low, high), weights, 1, True))
        self.assertEqual((counts['max_ties'], counts['pair_ties']), (2, 2))
        with self.assertRaises(ValueError):
            s.compare(Counter(), (low, high), (low, low), weights, 0, False)

    def test_fee_and_saturation(self):
        f = [0]*16
        f[1] = -14
        d = dict(before=24, features=f, tick=r.e.ENTRY, cue=1, hidden=[1011],
                 action=5, scores=[0]*7, updated=[1023], alive=1)
        self.assertEqual(s.effective(d)[1], -13)
        self.assertEqual(f[1], -14)
        traces = {(sign, 'switch'): [dict(d, intake=sign*5, good=sign > 0, after=22+sign*5)]
                  for sign in (-1, 1)}
        counts = Counter()
        s.physical(counts, traces, [1]+[0]*8+[1])
        self.assertEqual((counts['clipped_updates'], counts['fee_bin_corrected']), (2, 2))
        self.assertEqual((counts['update_changed'], counts['first_unequal_intake']), (0, 1))


class Public(unittest.TestCase):
    def setUp(self):
        self.report = json.loads((r.HERE/'results.json').read_bytes())

    def test_archive(self):
        self.assertEqual(self.report['sources'], r.sources())
        self.assertEqual(self.report['pilot'], r.pilot())
        self.assertEqual(self.report['larger']['origins'], dict(lost=384, entry_loss=2, exposed=126))

    def test_rectangles(self):
        for label in ('pilot', 'larger'):
            sample = self.report[label]
            totals = sample['totals']
            physical = totals['physical']
            self.assertEqual(physical['signed']+physical['neutral'], physical['choices'])
            self.assertEqual(2*physical['pre_feedback_pairs'], totals['opposite']['common_path'])
            self.assertLessEqual(physical['sign_changed'], physical['update_changed'])
            for arm in r.ARMS:
                context = totals[arm]
                self.assertLessEqual(context['matched_balance'], context['matched_bin'])
                self.assertLessEqual(context['sign_differs'], context['state_differs'])
                for kind in ('private', 'energy'):
                    row = totals[arm+'_'+kind]
                    self.assertEqual(row['corners'], 4*context['contexts'])
                    self.assertEqual((row['winner_reversals'], row['preference_reversals'],
                                      row['mixed_difference']), (0, 0, 0))
                    self.assertLessEqual(row['changed_contexts'], row['changed_endpoints'])
                    self.assertLessEqual(row['changed_endpoints'], 2*row['changed_contexts'])
                self.assertEqual(totals[arm+'_energy']['matched_bin_changed'], 0)
                self.assertLessEqual(totals[arm+'_private']['changed_contexts'], context['sign_differs'])

    def test_matched_effects(self):
        sample = self.report['larger']
        self.assertEqual(sample['predictions'], dict(private=True, energy=True))
        p, q = sample['totals'], sample['people']
        for kind, expected in (('private', (407, 11)), ('energy', (3314, 107))):
            name = 'opposite_'+kind
            self.assertEqual((p[name]['changed_contexts'], q[name]['changed_contexts']), expected)
        pairs = p['opposite']
        self.assertEqual((pairs['contexts'], pairs['matched_inputs'], pairs['observed_matched_inputs']),
                         (58380, 26994, 20))
        self.assertEqual((pairs['matched_physical_fields'], pairs['observed_matched_physical'],
                          q['opposite']['observed_matched_physical']), (26888, 18, 6))
        self.assertEqual(p['opposite_private']['matched_bin_changed'], 66)
