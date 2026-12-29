"""Regression cases for the detached ledger. No native simulation or refitting."""
import csv
from itertools import product
import json
import unittest

from . import analysis as a, ledger as l


class BitTests(unittest.TestCase):
    def test_selected(self):
        # The previous hand-built rule emerges for every attainable cell.
        full = json.loads((l.HERE/'selected.json').read_text())['full']
        for state, cue, good in product(range(2), repeat=3):
            i = 2*state + cue
            gather = (full['A'] >> i) & 1
            self.assertEqual(gather, state ^ cue)
            gain = gather and good
            after = (full['T'] >> (2*i + gain)) & 1
            self.assertEqual(after, state ^ (gather and not good))
            self.assertEqual(after, cue ^ gain)

    def test_additive(self):
        masks = {sum((b + x*(i%2) + h*(i//2) > 0) << i for i in range(4))
                 for b, x, h in product(range(-4, 5), repeat=3)}
        self.assertEqual(masks, {x for x in range(16) if l.eligible(x, 0)[1]})

    def test_trials(self):
        for domain in ('training', *l.EVALUATIONS):
            trials = iter(l.schedules(domain))
            for left in trials:
                right = next(trials)
                self.assertEqual([x[0] for x in left], [x[0] for x in right])
                self.assertTrue(all(x[1] != y[1] and x[3] != y[3]
                                    for x, y in zip(left, right, strict=True)))
                self.assertEqual(sum(r[2] for r in left), 27 if domain == 'mask' else 0)

    def test_counterfactual(self):
        # Desired labels cannot change choices, costs or gain.
        row = next(l.schedules('training'))
        altered = [(x, y, b, 1-d, p, k) for x, y, b, d, p, k in row]
        before, after = [a.play(6, 100, r) for r in (row, altered)]
        for field in ('ticks', 'changes', 'net', 'gains', 'gathers'):
            self.assertEqual(before[field], after[field])
        self.assertEqual(before['correct'] + after['correct'], len(row))

    def test_path(self):
        with (l.HERE/'scores.csv').open() as f:
            table = {(int(x), int(t)): int(v) for x,t,v in list(csv.reader(f))[1:]}
        self.assertEqual(len(table), 4096)
        result = json.loads((l.HERE/'results.json').read_text())
        self.assertEqual(sorted([list(code) for code, s in table.items() if s == max(table.values())]),
                         result['optimal_codes'])
        path = result['landscape']['neutral_allowed']['from_zero']
        self.assertEqual(path[0][:2], [0, 0])
        self.assertEqual(path[-1][-1], max(table.values()))
        for (x,t,s), (u,v,r) in zip(path, path[1:]):
            self.assertEqual((x ^ u).bit_count() + (t ^ v).bit_count(), 1)
            self.assertEqual((s,r), (table[x,t],table[u,v]))
            self.assertGreaterEqual(r,s)
        self.assertTrue(all(table[divmod(x,256)] <= table[0,0] for x in a.neighbors(0)))


if __name__ == '__main__':
    unittest.main()
