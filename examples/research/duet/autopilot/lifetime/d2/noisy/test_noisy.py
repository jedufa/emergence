"""Check the frozen design, terminal cases, paired controls and published totals."""
import csv
import unittest

from . import run as r

n, ledger = r.n, r.ledger


class Controls(unittest.TestCase):
    def test_schedule(self):
        for i in range(8):
            left, right = (n.schedule(name, i) for name in n.NOISE)
            self.assertEqual(len(left), 60)
            self.assertEqual([x[0] for x in left], [x[0] for x in right])
            for start in range(0, 60, 20):
                self.assertEqual(sum(x[0] for x in left[start:start+20]), 0)
            for x, y in zip(right[::2], right[1::2], strict=True):
                self.assertEqual(x[1], y[1])
            self.assertTrue(all(c in (-1, 1) and m in (0, 1) and f in (0, 1)
                                for c, m, f in left+right))
        with self.assertRaises(ValueError):
            n.schedule('burst', 8)

    def test_reward_only(self):
        offers = [(1, 0, 0), (1, 1, 1), (1, 1, 0), (1, 0, 1)]
        person = dict(energy=80, uptake=6, age=0, lifespan=384)
        costs = {i:(0, 20, 20) for i in range(4)}
        def play(arm):
            return ledger.play(person, costs, offers, 1, arm, n.selection())
        high = play('k2')
        self.assertEqual(high, play('sham'))
        self.assertEqual([d['cue'] for d in high], [1]*4)
        self.assertEqual([d['good'] for d in high], [True, False, False, True])
        self.assertEqual([d['event'][-1] for d in high], [2, 1, -1, -1])
        self.assertEqual([d['action'] for d in high], [5, 5, 5, 0])
        for arm in ('k1', 'collapse'):
            self.assertEqual([d['action'] for d in play(arm)], [5, 5, 0, 0])
        self.assertEqual([d['good'] for d in play('coin')], [False, True, False, True])

    def test_terminal(self):
        person = dict(energy=7, uptake=6, age=0, lifespan=384)
        path = ledger.play(person, {0:(0, 20, 20)}, [(1, 1, 1)]*60, 1, 'k2', n.selection())
        self.assertEqual(len(path), 1)
        self.assertEqual(path[0]['event'], (1, -1, 0, 1))
        row = ledger.score(path, 0)
        self.assertEqual((row['scheduled'], row['live'], row['deaths'], row['net']), (20, 1, 1, -7))
        self.assertEqual((row['latent'], row['realized'], row['bad_gathers']), (1, 0, 1))
        self.assertEqual(ledger.score(path, 1)['last5'], 0)


def read(name):
    with (n.HERE/name).open() as f:
        return [{k:v if k in ('noise', 'arm') else int(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


class Public(unittest.TestCase):
    def test_totals(self):
        r.verify()
        rows = read('totals.csv')
        self.assertEqual(len(rows), 36)
        for q in rows:
            self.assertEqual((q['copies'], q['scheduled']), (64, 1280))
            self.assertEqual(q['net'], 5*q['good_gathers']-7*q['bad_gathers']-q['upkeep'])
            self.assertEqual(q['entered'], q['deaths']+q['survived'])
            self.assertLessEqual(max(q['first5'], q['last5']), 320)
            self.assertLessEqual(max(q['latent'], q['realized']), q['live'])
            if q['arm'] == 'coin':
                self.assertEqual(2*q['latent'], q['live'])
        self.assertEqual(sum(q['deaths'] for q in rows), 41)
        self.assertEqual(sum(q['live'] for q in rows), 7*3840+3*3822+3402+3578)

    def test_pairs(self):
        totals, pairs = read('totals.csv'), read('pairs.csv')
        for q in pairs:
            self.assertEqual(q['pairs'], q['net_wins']+q['net_ties']+q['net_losses'])
            self.assertEqual(q['pairs'], q['latent_wins']+q['latent_ties']+q['latent_losses'])
        for name, net, early, late in [('independent', 56, -208, 68), ('burst', -1291, -191, 56)]:
            panel = [q for q in pairs if q['noise'] == name and q['arm'] == 'k1']
            group = next(q for q in panel if q['tape'] == -1 and not q['body'])
            self.assertEqual((group['net'], group['first5'], group['last5']), (net, early, late))
            for k in ('net', 'latent', 'realized', 'live'):
                self.assertEqual(group[k], sum(q[k] for q in panel if q['body']))
                self.assertEqual(group[k], sum(q[k] for q in panel if q['tape'] >= 0))
                self.assertEqual(group[k], sum(q[k]*(1 if q['arm'] == 'k2' else -1) for q in totals
                                               if q['noise'] == name and q['arm'] in ('k1', 'k2')))
