"""Independent checks for schedule coverage, archived edge accounting and causal controls."""
from collections import Counter
import csv
import json
from math import comb
import unittest

from . import exchange, model as m, query, run, scoring


def records(name):
    with (run.HERE/name).open() as stream:
        return list(csv.DictReader(stream))


class DesignTests(unittest.TestCase):
    def test_orders_and_opposing_assignments(self):
        for n in m.LENGTHS:
            orders = set(m.orders(n))
            self.assertEqual(len(orders), comb(n, n//2))
            for order in orders:
                self.assertEqual(order.count('1'), n//2)
                for i, good in enumerate(map(int, order)):
                    a, b = [m.training_cue(k, n, i, good) for k in ('A', 'B')]
                    self.assertEqual({a, b}, {39, 41})
                    self.assertEqual(a == 41, bool(good) if i < n//2 else not good)
                    self.assertEqual(m.training_cue('N', n, i, good), 40)

    def test_tied_truth_and_no_same_scent_default(self):
        self.assertEqual(scoring.outcomes(m.phase('11001100')), ((0, 1), (1, 1)))
        self.assertEqual(scoring.outcomes(m.phase('101010')), ((0, 2),))
        self.assertEqual(scoring.outcomes(m.phase('010101')), ((1, 2),))
        self.assertIsNone(scoring.last_at_cue('1111100000', 'A', 39))

    def test_wrong_ledger_and_transcript(self):
        samples = json.loads((run.HERE/'calibration.json').read_bytes())['samples']
        samples[10][10] = 1
        with self.assertRaises(ValueError):
            m.physical(samples)
        with self.assertRaises(ValueError):
            m.Transcript(iter([b'path 10 5 1\n'])).emit('path', 10, 5, 0)


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orders = {r['order']: r for r in records('orders.csv')}
        cls.scores = {tuple(r[k] for k in scoring.Scores.columns[:5]): r for r in records('scores.csv')}
        cls.pairs = records('pairs.csv')

    def test_failure_accounting_and_abundance(self):
        self.assertEqual(len(self.orders), 1266)
        for row in self.orders.values():
            self.assertEqual(row['neutral'].split('/')[:3], row['A'].split('/')[:3])
            self.assertEqual(row['A'], row['B'])
        counts = Counter((r['neutral'][0], r['abundant'][0]) for o, r in self.orders.items()
                         if len(o) == 12)
        self.assertEqual(counts, {('C','C'): 80, ('D','D'): 654, ('R','C'): 175, ('R','D'): 15})

    def test_phase_break_from_raw_actions(self):
        counts = Counter()
        for order, r in self.orders.items():
            if len(order) != 10 or not r['extra']:
                continue
            status, energy, hidden, action, silent = r['extra'].split('/')
            self.assertEqual((status, energy, order[-1], silent), ('C', '12', '0', '5'))
            even = order[1::2].count('1')
            self.assertEqual(int(hidden), -34+14*even)
            self.assertEqual(action == '5', even < 3)
            counts[action] += 1
        self.assertEqual(counts, {'5': 55, '0': 35})
        for law, delta in [('odd', 330), ('even', -440)]:
            row = self.scores['10', 'base_extra', 'cross', law, 'intact']
            self.assertEqual(int(row['delta2']), 2*delta)
            self.assertEqual(int(row['change2']), 2*(delta-4*90))

    def test_payoff_and_survival_have_separate_denominators(self):
        row = self.scores['10', 'base', 'cross', 'even', 'intact']
        self.assertEqual((row['delta2'], row['alive2'], row['equal_delta']), ('-220','100','1/11'))
        for n, matched in [('10', 89), ('12', 80)]:
            for probe in query.BASE:
                row = self.scores[n, 'binding', probe, 'both', 'intact']
                rule = self.scores[n, 'binding', probe, 'both', 'at_cue']
                self.assertEqual(int(row['correct2']), 4*matched)
                self.assertEqual(int(rule['correct2']), 8*matched)
                self.assertEqual(int(rule['delta2']), 24*matched)

    def test_all_adjacent_exchanges_including_nulls(self):
        complete = {o for o, r in self.orders.items() if len(o) == 10 and r['extra']}
        expected = set()
        for left in complete:
            for i in range(7):
                if left[i:i+2] == ('01' if i%2 else '10'):
                    right = left[:i]+left[i:i+2][::-1]+left[i+2:]
                    if right in complete:
                        expected.add((left, right, i+2))
        self.assertEqual(len(expected), len(self.pairs))
        self.assertEqual(expected, {(r['left'], r['right'], int(r['age'])) for r in self.pairs})
        self.assertEqual(Counter(r['boundary'] for r in self.pairs), {'cross': 87, 'same': 89})

    def test_long_delay_transfer_from_strands(self):
        tape = m.physical(json.loads((run.HERE/'calibration.json').read_bytes())['samples'])
        _, policy, genes = m.donor()
        design = query.design(tape, policy)
        a, b = '1001011010', '0101011010'
        complete = {o: query.replay(tape, policy, genes, m.Transcript(None), o, design, {})['N']
                    for o in (a, b)}
        log = m.Transcript(None)
        initial, branches = exchange.pair(tape, policy, genes, log, design, complete, a, 2, b)
        self.assertEqual(initial, [(14, (0, -10)), (14, (0, -24))])
        row = next(r for r in self.pairs if r['left'] == a and r['right'] == b)
        self.assertEqual(log.sha.hexdigest(), row['sha256'])
        for arm, expected in [('untouched', (5, 0)), ('sham', (5, 0)), ('peer', (0, 5)), ('zero', (5, 5))]:
            self.assertEqual(tuple(branches[i, arm][1][11]['intact', 0].action for i in range(2)),
                             expected)
