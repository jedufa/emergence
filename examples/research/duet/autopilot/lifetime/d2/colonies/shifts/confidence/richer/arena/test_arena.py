"""Reproduce the first arena on both builds and audit all terminal accounting."""
import json
import unittest

from . import generate as g, report as r


class ArenaTests(unittest.TestCase):
    def test_selected_neighbours(self):
        parent, removed, child = g.codes()
        self.assertEqual(child, g.v.selected())
        for rival, index, target in ((parent, 13, '6'), (removed, 25, '2')):
            self.assertEqual([i for i in range(56) if rival[i] != child[i]], [index])
            self.assertEqual(rival[index], target)
            self.assertEqual(int(rival[index]) ^ int(child[index]), 4)

    def test_unchanged_rules(self):
        for alt in (False, True):
            old = g.g.driver(alt).split('void branch(')[1]
            body = g.driver(alt).split('void branch(')[1]
            self.assertNotIn('mut(', body)
            self.assertNotIn('flip(', body)
            # The full choice and payment logic comes from the original experiment.
            scoring = old[old.index('int cue='):old.index('++a.died;')]
            self.assertIn(scoring, body)
            self.assertNotIn('focal', scoring)
            self.assertIn('slot=space(N);', body)
            self.assertIn('int i=space(free.size());', body)
            self.assertIn('0,64,0,x.focal', body)

    def test_zeros_count(self):
        rows = [dict.fromkeys(g.FIELDS[3:], 0) for _ in range(4)]
        for row, counts in zip(rows, [(0,0), (3,3), (2,0), (0,1)], strict=True):
            row['focal'], row['other'] = counts
        outcome, diffs = r.cell(rows)
        self.assertEqual(diffs, [0, 0, 2, -1])
        self.assertEqual(outcome['focal_minus_rival']['mean'], 0.25)
        self.assertEqual(outcome['focal_minus_rival']['ties'], 2)
        self.assertEqual(set(outcome['endpoints'].values()), {1})

    def test_audit(self):
        actual = r.report()
        self.assertEqual(actual, json.loads((g.HERE/'results.json').read_text()))
        self.assertEqual((actual['assignments'], actual['matched_ids']), (2304, 256))
        for arms in actual['cells'].values():
            for record in arms.values():
                self.assertEqual(sum(record['endpoints'].values()), 256)
                self.assertEqual(record['focal_minus_rival']['n'], 256)
        data = (g.HERE/'terminal.csv').read_bytes()
        row = next(iter(r.load(data).values()))
        with self.assertRaises(ValueError):
            r.load(data+data.splitlines(keepends=True)[1])
        with self.assertRaises(ValueError):
            r.validate(dict(row, energy=row['energy']+1))

    def test_replay_first_id(self):
        prefix = (g.HERE/'terminal.csv').read_text().splitlines(keepends=True)[:10]
        self.assertEqual(g.paired(count=1), ''.join(prefix))
