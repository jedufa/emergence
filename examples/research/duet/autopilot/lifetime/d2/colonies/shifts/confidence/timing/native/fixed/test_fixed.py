"""Small data and intervention checks without dispatch."""
import json
import unittest

from . import experiment as e


class TestFixed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = e.g.read(e.HERE/'worlds.csv', e.COLUMNS, e.METRICS)

    def test_exact_paired_fates(self):
        out = e.audit(self.rows)
        self.assertEqual(out, json.loads((e.HERE/'results.json').read_bytes()))
        for v in out.values():
            self.assertEqual(len(v['pairs']), 15)
            for pair, cells in v['pairs'].items():
                a, b = pair.split('_')
                self.assertEqual(sum(cells.values()), 64)
                self.assertEqual(cells['first_only']+cells['both'], v['totals'][a]['surviving_worlds'])
                self.assertEqual(cells['second_only']+cells['both'], v['totals'][b]['surviving_worlds'])

    def test_same_address_across_rotations_and_fields_for_reused_origin(self):
        seen = {}
        for r in self.rows:
            if r['policy'] == 'shared' and r['returned']:
                rows = [k for k in e.ADDRESSES if r[k]]
                self.assertEqual(len(rows), 1)
                self.assertNotEqual(rows[0], 'row0')
                self.assertEqual(seen.setdefault(r['origin'],rows[0]), rows[0])
        self.assertTrue(seen)

    def test_zero_disallowed_in_blind_arms(self):
        for p in ('blind','shared'):
            r = next(r for r in self.rows if r['policy']==p and r['returned'])
            a = next(k for k in e.ADDRESSES if r[k])
            with self.assertRaisesRegex(ValueError, 'blind address'):
                e.validate(dict(r, row0=1, **{a:r[a]-1}))

    def test_missing_first_or_later_harvest_match_rejected(self):
        r = next(r for r in self.rows if r['policy']=='harvest' and r['returned'])
        for key in ('first_harvest_match', 'later_harvest_matches'):
            with self.assertRaises(ValueError):
                e.validate(dict(r, **{key:r[key]-1}))

    def test_refuse_omitted_rows_and_stale_source(self):
        with self.assertRaises(ValueError):
            e.audit(self.rows[:-1])
        with self.assertRaises(ValueError):
            e.controller('struct Config {};')


if __name__ == '__main__':
    unittest.main()
