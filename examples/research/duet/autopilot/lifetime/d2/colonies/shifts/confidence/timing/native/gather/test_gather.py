"""Small offline checks of the static gather comparison."""
import json
import unittest

from . import experiment as e


class TestGather(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = e.g.read(e.HERE/'worlds.csv', e.COLUMNS, e.METRICS)

    def test_paired_fates_and_birth_counts(self):
        out = e.audit(self.rows)
        self.assertEqual(out, json.loads((e.HERE/'results.json').read_bytes()))
        for v in out.values():
            total = v['totals']
            for side in ('active','harvest'):
                for measure, key in [('survival','surviving_worlds'), ('births','births')]:
                    x = v['pairs']['gather_minus_'+side][measure]
                    self.assertEqual(x['wins']+x['losses']+x['ties'],64)
                    self.assertEqual(x['difference'],total['gather'][key]-total[side][key])

    def test_start_mismatch_rejected(self):
        rows = list(self.rows)
        rows[0] = dict(rows[0],initial_sha256='0'*64)
        with self.assertRaisesRegex(ValueError, 'starting state'):
            e.audit(rows)

    def test_impossible_harvest_rejected(self):
        row = self.rows[0]
        with self.assertRaisesRegex(ValueError, 'gather accounting'):
            e.validate(dict(row,attempts=row['decisions']+1))
        with self.assertRaisesRegex(ValueError, 'gather accounting'):
            e.validate(dict(row,spoiled=row['spoiled']+1))

    def test_missing_world_and_stale_controller_rejected(self):
        with self.assertRaises(ValueError):
            e.audit(self.rows[1:])
        with self.assertRaises(ValueError):
            e.controller('struct Config {};')


if __name__ == '__main__':
    unittest.main()
