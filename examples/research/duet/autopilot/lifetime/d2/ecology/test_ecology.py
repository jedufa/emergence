"""Integrity checks for the separate D4 observational join."""
import json
from pathlib import Path
import tempfile
import unittest

from . import run as r


class Ecology(unittest.TestCase):
    def test_registered_counts(self):
        record = r.report((r.HERE / 'joined.csv').read_bytes())
        self.assertEqual(record, json.loads((r.HERE / 'results.json').read_text()))
        self.assertEqual([x['subjects'] for x in record['stages'].values()], [282, 237, 87, 1, 14, 3])
        self.assertEqual(record['observed']['latest_no_probe_hit'], 27)
        self.assertEqual(record['observed']['harm_no_probe_hit'], 8)
        self.assertEqual(record['total']['both_paths'], record['total']['harm'])
        self.assertEqual(record['stages']['action']['latest_energy']['gain'], 0)

    def test_origin_totals(self):
        record = json.loads((r.HERE / 'results.json').read_text())
        for col in ('latest_energy', 'harm_energy', 'latest_alive', 'harm_alive'):
            for metric in ('total', 'loss', 'gain', 'tied'):
                self.assertEqual(record['total'][col][metric],
                                 sum(g[col][metric] for g in record['origins']))
            self.assertLess(record['omission'][col][0], 0)
            self.assertGreater(record['omission'][col][1], 0)

    def test_missing_and_duplicate(self):
        raw = (r.HERE / 'joined.csv').read_bytes()
        with self.assertRaises(ValueError):
            r.report(raw.split(b'\n', 2)[0] + b'\n' + raw.split(b'\n', 2)[2])
        subject = dict(seed=1, arm='a', slot=1, uid=2, trial='intact')
        with self.assertRaisesRegex(ValueError, 'duplicate trial'):
            r.join([], [subject, subject])
        with tempfile.TemporaryDirectory() as dest:
            (Path(dest)/'audit.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'source mismatch'):
                r.compact(Path(dest))

    def test_inconsistent_path(self):
        with self.assertRaisesRegex(ValueError, 'non-nested'):
            r.stage(dict(zip(r.TRACK, [5, 2, 1, 0, 1])))
