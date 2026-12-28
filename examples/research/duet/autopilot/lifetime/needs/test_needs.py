from copy import deepcopy
import json
import unittest

from . import history, run


class Needs(unittest.TestCase):
    def test_denominators(self):
        result = run.verify()
        self.assertEqual(result['population'], dict(lost=384, entry_loss=2, exposed=126))
        self.assertEqual(result['points_per_uid'], 80)
        for group in result['profiles'].values():
            self.assertEqual(sum(group.values()), 126)

    def test_direction_and_ties(self):
        # A tie for gather with rest always goes to rest.
        result = run.compare([([0]*7, [0]*5+[1, 0])])
        for k in ('winner', 'score', 'order', 'gather_high', 'rest_low', 'tied'):
            self.assertEqual(result[k], 1)
        self.assertEqual(result['gather_low'], 0)
        # Another action can win despite a change in relative task preference.
        other = run.compare([([1, 3, 0, 0, 0, 0, 0], [1, 3, 0, 0, 0, 2, 0])])
        self.assertEqual((other['winner'], other['order']), (0, 1))

    def test_factual_corruption(self):
        entry = next(r for r in map(json.loads, (run.DATA/'entries.jsonl').read_text().splitlines())
                     if r['person'])
        archive = next(a for a in run.n.assignments()[1] if a['seed'] == entry['seed'])
        for field in ('scores', 'features'):
            record = deepcopy(entry)
            record['first']['8'][field][0] += 1
            with self.assertRaises((ValueError, AssertionError, RuntimeError)):
                run.factorial(archive, record)

    def test_constant_offset(self):
        results, witnesses = history.contrast({'8': [0]*7}, [0]*7, [96]*7, (0,), (1,))
        self.assertEqual((results['scores'], results['relative'], results['flips']), (1, 0, 0))
        self.assertFalse(witnesses)

    def test_one_reading(self):
        report = history.verify()
        self.assertEqual(report['updates'], 126*(1+11*2*2*2)*11)
