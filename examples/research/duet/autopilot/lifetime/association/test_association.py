"""Small deterministic tests without development, selection or native builds."""

import json
from unittest import TestCase

from . import protocol as task, run


class AssociationTests(TestCase):
    def test_histories_and_targets(self):
        for cues in task.CUES.values():
            a, b = cues
            for gap in (6, 7):
                histories = [task.history(cues, *case, gap) for case in task.HISTORIES]
                self.assertEqual(histories, [prefix + (48,)*gap for prefix in (
                    (*a, 84, 48, *b, 12), (*a, 12, 48, *b, 84),
                    (*b, 84, 48, *a, 12), (*b, 12, 48, *a, 84))])
        self.assertEqual(task.TARGETS, (5, 0, 0, 5, 0, 5, 5, 0))

    def test_controls(self):
        controls = task.controls()
        self.assertEqual(set(controls['shortcut_maxima'].values()), {4})
        for row in controls['indexed_memory'].values():
            self.assertEqual(row, {'6': 8, '7': 8})
        # A query-independent bias flips all four pairs, correctly in one direction.
        counts, flags = task.measure([5, 5, 0, 0]*2, [True]*8)
        self.assertEqual((counts['correct'], counts['changed'], counts['correct_pairs']),
                         (4, 4, 2))
        self.assertTrue(flags['correct_to_rest'])
        self.assertFalse(flags['both_directions'])
        # Winning actions can change without ever being correct.
        counts, _ = task.measure([1, 1, 4, 4]*2, [True]*8)
        self.assertEqual((counts['changed'], counts['correct_pairs']), (4, 0))

    def test_ties(self):
        answers = [(w, (), tuple(int(i == w) for i in range(7))) for w in task.TARGETS]
        self.assertTrue(run.measure(answers)[1]['strict'])
        answers[1] = (0, (), (0,)*7)
        counts, flags = run.measure(answers)
        self.assertEqual(counts['unique_correct'], 7)
        self.assertTrue(flags['complete'])
        self.assertFalse(flags['strict'])

    def test_independent_forks(self):
        # One accumulator with a negative self-link and gather weight.
        cap = dict(agent='1', actual='5', factual_hidden='30', prefix='0',
                   oldest_first='0 0 0 0 0 0 30', first_strand='1 0 0 0 0 0 0 1 0 -1',
                   second_strand='', gain='96', native_scores='0 0 0 0 0 0 0')
        readers = run.readers(cap)
        model, _ = readers
        for gap in (6, 7):
            ordinary, reset = run.replay(*readers, task.CUES['order'], gap)
            self.assertEqual(model.initial, (30,))
            # First history ends at 18. Even gaps retain 18, odd gaps yield 30.
            expected = (66, -30) if gap == 6 else (78, -18)
            self.assertEqual(tuple(row[1][0] for row in ordinary[:2]), expected)
            self.assertEqual([r[1][0] for r in reset], [48, -48]*4)
            self.assertEqual([r[0] for r in reset], [5, 0]*4)
            for i in range(0, 8, 2):
                self.assertEqual(ordinary[i][1][0] - ordinary[i+1][1][0], 96)
        with self.assertRaises(ValueError):
            run.readers(dict(cap, prefix='1024'))

    def test_origin_incidence(self):
        table = run.Totals()
        for seed in (1, 1, 2):
            table.add(seed, dict(complete=True, strict=False))
        self.assertEqual(table.report(3), dict(members=dict(complete=3, strict=0),
                                               origins=dict(complete=2, strict=0)))

    def test_receipt(self):
        result = json.loads((run.HERE/'results.json').read_bytes())
        self.assertEqual(result['plan_sha256'], run.digest((run.HERE/'PLAN.md').read_bytes()))
        self.assertEqual(result['controls'], task.controls())
        self.assertEqual(result['ordinary_queries'], 34215*32)
        for group in result['conditions'].values():
            for key in ('6', '7', 'reset'):
                row = group[key]
                self.assertEqual(sum(row['histogram']), result['members'])
                self.assertEqual(row['counts']['correct'],
                                 sum(i*n for i, n in enumerate(row['histogram'])))
                self.assertEqual(row['members']['strict'], row['unique_correct_histogram'][8])
            for flag, n in group['either_gap']['members'].items():
                union = group['6']['members'][flag] + group['7']['members'][flag]
                self.assertEqual(n, union - group['both_gaps']['members'][flag])
