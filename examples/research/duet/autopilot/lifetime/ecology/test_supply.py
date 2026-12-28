"""Paired delivery and first-divergence checks for the stock comparison."""
import copy
import json
import unittest

from examples.research.duet.autopilot.lifetime.ecology import readout, supply as s


class StockProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = s.e.HERE/'stock'
        cls.archive = s.e.assignments()
        cls.base = [json.loads(x) for x in (s.e.HERE/'data/receipts.jsonl').read_bytes().splitlines()]
        cls.stock = [json.loads(x) for x in (cls.folder/'stock8.jsonl').read_bytes().splitlines()]

    def test_receipts(self):
        report = s.verify(self.folder)
        self.assertEqual(report['branches'], 192)
        for level in s.LEVELS:
            profile = report['stocks'][str(level)]
            self.assertEqual(sum(p['scheduled'] for p in profile['switch']['phases']), 384)
            self.assertLessEqual(profile['switch_splits'], 8)

    def test_first_difference_scores(self):
        report = readout.inspect(self.folder)
        self.assertEqual(report, json.loads((self.folder/'readout.json').read_bytes()))
        for level in s.LEVELS:
            pair = report['fixed'][str(level)]['first_changes']
            self.assertEqual(pair['pairs_with_split'], 48)
            self.assertEqual(pair['left_gather'], 48)
        trial = s.e.audit(self.stock[0], self.archive[0])
        base = s.e.audit(self.base[0], self.archive[0])
        key = next(iter(base))
        trial[key][0]['scores'][3] += 1
        with self.assertRaisesRegex(ValueError, 'stock inputs cannot explain first split'):
            readout.count_splits(base[key], trial[key], self.stock[0]['person']['policy'], {})

    def test_change_only_stock(self):
        trace = next(iter(s.e.audit(self.base[0], self.archive[0]).values()))
        self.assertEqual(s.first_split(trace, trace)['split_tick'], '')
        other = copy.deepcopy(trace)
        other[0]['features'][3] -= 1
        other[0]['features'][15] -= 2
        other[1]['action'] = (trace[1]['action'] + 1) % 7
        self.assertEqual(s.first_split(trace, other)['split_tick'], 1)
        other[0]['features'][1] -= 1
        with self.assertRaisesRegex(ValueError, 'non-stock observation'):
            s.first_split(trace, other)

    def test_wrong_supply_and_missing_identity(self):
        with self.assertRaisesRegex(ValueError, 'incorrect stock'):
            s.compare(16, self.archive, self.base, self.stock)
        with self.assertRaises(ValueError):
            s.compare(8, self.archive, self.base, self.stock[:-1])


if __name__ == '__main__':
    unittest.main()
