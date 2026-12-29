"""Check wait semantics, paired accounting, censoring and the small public reconstruction."""
import csv
from fractions import Fraction
from itertools import groupby
import json
import unittest

from . import run as r

n, ledger, audit = r.n, r.ledger, r.audit


class Controls(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(n.TRIALS), 17)
        self.assertEqual(n.schedule('stationary', 0), [1]*96)
        for regime, low, high in [('slow', 12, 19), ('fast', 3, 7)]:
            previous = {tuple(1 if v else -1 for v in q)
                        for fit in (True, False) for q in n.select.tapes(regime, fit)}
            schedules = {tuple(n.schedule(regime, i)) for i in range(8)}
            self.assertEqual(len(schedules), 8)
            self.assertFalse(schedules & previous)
            for tape in schedules:
                self.assertEqual((len(tape), tape[0], set(tape)), (96, 1, {-1, 1}))
                intervals = [len(list(g)) for _, g in groupby(tape)]
                self.assertTrue(all(low <= k <= high for k in intervals[:-1]))
                self.assertTrue(1 <= intervals[-1] <= high)
        with self.assertRaises(ValueError):
            n.schedule('slow', 8)

    def test_reset_preserves_wait(self):
        table = n.selection()['full']
        lost = dict(alive=1, before=40, after=33)
        self.assertEqual(audit.event(1, 0, 'full', lost, table), (1, 0, 0, 1, 0, 1, 6))
        self.assertEqual(audit.event(1, 0, 'sham', lost, table), (1, 0, 0, 1, 1, 1, 6))
        self.assertEqual(audit.event(1, 0, 'reset', lost, table), (1, 0, 0, 1, 1, 0, 6))
        self.assertEqual(audit.event(0, 0, 'reset', lost, table), (0, 0, 0, 0, 1, 0, 16))
        self.assertEqual(audit.event(1, 4, 'reset', lost, table), (1, 4, -1, -1, 0, 1, 3))

    def test_death(self):
        tables = n.selection()
        person = dict(age=0, energy=7, lifespan=10, uptake=6)
        costs = dict(observed=1, bills=[], health_end=0)
        series = [False]+[True]*95
        steps, events = ledger.play(person, costs, series, 'reset', tables)
        self.assertEqual((len(steps), steps[0]['after'], steps[0]['alive']), (1, 0, 0))
        self.assertEqual(events, [(0, 0, -1, -1, 0, 0, 0)])
        data = ledger.measure((steps, events), series, costs, person)
        self.assertEqual((data['net'], data['energy_deaths'], data['unreached_good']), (-7, 1, 95))
        costs.update(health_end=1, bills=[1])
        steps, events = ledger.play(person, costs, [True]*96, 'full', tables)
        self.assertEqual((len(steps), steps[0]['after'], steps[0]['alive']), (1, 11, 0))
        self.assertEqual(events[0][2], -1)
        with self.assertRaises(ValueError):
            ledger.play(person, dict(costs, health_end=0), [True]*96, 'full', tables)


def read(name):
    with (n.HERE/name).open() as f:
        return [{key: value if key in ('regime', 'arm') else int(value)
                 for key, value in row.items()} for row in csv.DictReader(f)]


class Public(unittest.TestCase):
    def test_reconstruct(self):
        r.verify()
        totals = read('totals.csv')
        self.assertEqual((sum(t['copies'] for t in totals), sum(t['live'] for t in totals)),
                         (816, 67846))
        for t in totals:
            self.assertEqual(t['net'], 5*t['gains']-7*t['bad']-t['upkeep'])
            self.assertEqual(t['scheduled_good'], 48*t['copies'])
            self.assertEqual(t['deaths']+t['survived'], t['copies'])
        data = json.loads((n.HERE/'results.json').read_bytes())
        self.assertEqual([row['observed'] for row in data['environments']], [63, 80, 96, 96])

    def test_witness(self):
        cases = read('cases.csv')
        self.assertEqual(len(cases), 136)
        self.assertEqual(sum(bool(q['loss']) for q in cases), 127)
        self.assertEqual(sum(q['diverged'] for q in cases), 126)
        self.assertEqual(sum(q['both_retried'] for q in cases), 126)
        self.assertEqual(sum(bool(q['before']) for q in cases), 63)
        for q in cases:
            if q['before']:
                self.assertTrue(q['before'] < q['first_gain'] < q['after'])
            if q['loss']:
                self.assertLess(q['first_gain'], q['loss'])
            if q['both_retried']:
                self.assertGreaterEqual(q['full_live'], q['loss']+7)
                self.assertGreaterEqual(q['reset_live'], q['loss']+17)
            if q['sign'] == 1:
                self.assertEqual(q['full_net'], q['no_bit_net'])
        sample = next(q for q in cases if (q['regime'], q['index'], q['body'], q['sign']) ==
                      ('slow', 0, 1, -1))
        self.assertEqual(tuple(sample[k] for k in
                              ('before', 'first_gain', 'loss', 'after', 'full_net', 'reset_net')),
                         (1, 18, 26, 26, 74, 108))

    def test_pairs_and_mix(self):
        cases = read('cases.csv')
        pairs = {(q['regime'], q['arm']): q for q in read('pairs.csv') if not q['body']}
        for arm in n.ARMS[1:]:
            groups = [pairs[k, arm] for k in n.REGIMES]
            pooled, raw = pairs['equal', arm], pairs['raw', arm]
            self.assertEqual(Fraction(pooled['net_delta'], pooled['weight']),
                             sum(Fraction(g['net_delta'], g['pairs']) for g in groups)/3)
            self.assertEqual(pooled['wins']+pooled['ties']+pooled['losses'], 136)
            self.assertEqual(raw['net_delta'], sum(q['full_net']-q[arm+'_net'] for q in cases))
            for q in cases:
                if q['full_live'] == q[arm+'_live']:
                    self.assertEqual(q['full_net']-q[arm+'_net'], q[arm+'_common'])
        for arm, threshold in [('no_bit', Fraction(19, 100)), ('one_step', Fraction(3, 8))]:
            fixed, slow, fast = [pairs[k, arm]['net_delta'] for k in n.REGIMES]
            self.assertEqual(threshold*fixed/8+(1-threshold)*(slow+fast)/128, 0)
        self.assertEqual([pairs['equal', arm]['net_delta'] for arm in n.ARMS[1:]],
                         [-152, 344, 3250, 0, 2734])
        self.assertEqual(pairs['raw', 'no_bit']['net_delta'], -223)
        self.assertEqual(pairs['equal', 'one_step']['common_delta'], 320)
