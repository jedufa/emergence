"""Offline corruption and threshold checks for the all-member screen."""
from contextlib import ExitStack
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from . import actors, capture, countercheck, records, run, screen


class Rosters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = capture.panel()
        cls.page = json.loads((run.OUTPUT/'level-1.jsonl').read_bytes().splitlines()[0])
        _, cls.row, cls.original = cls.panel[cls.page['seed']]

    def test_denominators(self):
        report = run.generate(run.OUTPUT)
        self.assertEqual(len(self.panel), 512)
        for family, (n, members) in capture.EXPECTED.items():
            summary = report['families'][family]
            self.assertEqual(summary['ranked']['individuals']['eligible'], n)
            self.assertEqual(summary['additional']['individuals']['eligible'], members-n)
            self.assertEqual(summary['all']['individuals']['full'],
                             n + summary['additional']['individuals']['unresolved'])

    def test_one_history_controls(self):
        report = countercheck.inspect()
        self.assertEqual(report, json.loads((run.OUTPUT/'countercheck.json').read_bytes()))
        self.assertEqual(report['selected'], report['identical'])

    def test_bad_snapshot(self):
        for kind in ('member', 'frame', 'strand', 'base', 'digest'):
            with self.subTest(kind=kind):
                blob = deepcopy(self.page)
                if kind == 'member':
                    blob['members'].pop()
                if kind == 'frame':
                    blob['proof']['prior_sha256'] = '0'*64
                if kind == 'strand':
                    blob['members'][0][2] = -1
                if kind == 'base':
                    blob['members'][0][4] += 1
                if kind == 'digest':
                    blob['capture_sha256'] = '1'*64
                with self.assertRaises(ValueError):
                    records.unpack(blob, self.row)

    def test_missing_full_replay(self):
        result = deepcopy(self.page['result'])
        result['full'].pop()
        with self.assertRaises(ValueError):
            run.describe(self.row, self.original, result)

    def test_thresholds(self):
        boundary = [8, 8, 6, 3, 3, 12, 12, 6, 6]
        self.assertTrue(run.qualifies(boundary))
        for i in range(3, 9):
            low = boundary.copy()
            low[i] -= 1
            self.assertFalse(run.qualifies(low))
        with self.assertRaises(ValueError):
            run.individual('W', [8, 4, 6, *boundary[3:]])

    def test_incomplete_bound_routes_to_exact(self):
        # The mocked classifier admits both winners on every cue, but
        # neither subdivision nor the scalar check gives a certificate.
        plan = screen.q.schedule(self.row['seed'], 'level')
        with patch.object(screen.native.Model, 'ceiling', return_value=dict(both=True, gap_both=True)), \
             patch.object(screen.bounds, 'scalar_certificate', return_value=None), \
             patch.object(screen.bounds, 'choices', return_value={0, 5}), \
             patch.object(screen.bounds, 'can_score', return_value={'status': 'unknown'}):
            stage, _ = screen.filter_model(self.row['capture'], plan)
            self.assertEqual(stage, 'U')
            self.assertIn(stage, screen.REPLAY)

    def test_ranked_exact_reconstruction(self):
        plan = screen.q.schedule(self.row['seed'], 'level')
        cap = self.row['capture']
        with ExitStack() as stack:
            verifier = actors.Actors(stack, {}, False)
            pair = actors.both_histories(plan, cap, verifier)
            stage, _ = screen.filter_model(cap, plan)
            full, _, _ = screen.exact(cap, plan, stage, self.original, pair)
            self.assertEqual(full, next(r for r in self.page['result']['full'] if r['ranked']))
            self.assertEqual(verifier.steps, 2 * (192 + sum(plan.gaps)) + 64)


if __name__ == '__main__':
    unittest.main()
