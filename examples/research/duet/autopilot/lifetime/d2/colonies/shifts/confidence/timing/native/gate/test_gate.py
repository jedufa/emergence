"""Audit the readout comparison offline. No experiment dispatch."""
import json
import unittest

from . import experiment as e


class TestGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = e.read(e.HERE/'worlds.csv')

    def test_exact_fates(self):
        results = e.audit(self.rows)
        self.assertEqual(results, json.loads((e.HERE/'results.json').read_bytes()))
        for panel in results.values():
            self.assertEqual(len(panel['pairs']), 10)
            for name, pair in panel['pairs'].items():
                a, b = name.split('_')
                self.assertEqual(sum(pair.values()), 64)
                self.assertEqual(pair['first_only']+pair['both'], panel['totals'][a]['surviving_worlds'])
                self.assertEqual(pair['second_only']+pair['both'], panel['totals'][b]['surviving_worlds'])

    def test_dropped_or_duplicated_origin(self):
        with self.assertRaises(ValueError):
            e.audit(self.rows[1:])
        duplicate = [self.rows[1], *self.rows[1:]]
        with self.assertRaisesRegex(ValueError, 'assignments'):
            e.audit(duplicate)

    def test_complementary_gates_on_their_own_paths(self):
        for policy in e.MODES:
            row = next(r for r in self.rows if r['policy'] == policy)
            with self.assertRaises(ValueError):
                e.validate(dict(row, restricted=0 if row['restricted'] else row['decisions']))
            with self.assertRaises(ValueError):
                e.validate(dict(row, returned=row['ever_signed']+1))

    def test_counts_are_charged_to_their_world(self):
        with self.assertRaises(ValueError):
            e.validate(dict(self.rows[0], deaths=self.rows[0]['deaths']+1))
        with self.assertRaises(ValueError):
            e.validate(dict(self.rows[0], started=0))

    def test_stale_controller_rejected(self):
        with self.assertRaisesRegex(ValueError, 'anchor drift'):
            e.diagnostic_controller('struct Config {};')


if __name__ == '__main__':
    unittest.main()
