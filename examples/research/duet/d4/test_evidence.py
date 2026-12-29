"""Offline release checks. No new origins, historical edits or GPU jobs."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from . import audit, calibration, describe, run as r

DATA = r.HERE/'data'


class D4Evidence(unittest.TestCase):
    def test_reservations(self):
        keys = subprocess.check_output([sys.executable, '-BS', r.HERE/'reservations/check.py'])
        self.assertEqual(len(set(keys.splitlines())), 288)
        self.assertEqual(r.sha256(keys).hexdigest(),
                         'bfe027b0d8f34a3af8db5c7f63468498df681742ec2450d567a289683806d84b')

    def test_calibration(self):
        folder = DATA/'calibration'
        self.assertEqual(calibration.summarize((folder/'trials.csv').read_bytes()),
                         (folder/'summary.csv').read_bytes())
        self.assertEqual(r.digest(folder/'trials.csv'),
                         '72f15dc3dfbe3e27f20f33e7229b5e13355a09d716acae89b3488e679e04d8d0')

    def test_diagnostics_and_unselected_denominators(self):
        for cohort, n in zip(r.COHORTS, (16, 64), strict=True):
            folder = DATA/cohort
            observed = describe.describe(folder, cohort)
            self.assertEqual(observed, json.loads((folder/'behavior.json').read_text()))
            for arm in r.ARMS:
                self.assertEqual(observed[arm]['assigned'], n)
            with (folder/'results.csv').open() as src:
                first = next(csv.DictReader(src))
            x = describe.decode(first)
            self.assertIn('attack_attempts', x)
            self.assertNotIn('emit', x)
            with self.assertRaises(ValueError):
                describe.decode({**first, 'bad': int(first['bad'])+1})

    def test_alignment(self):
        with (DATA/'placement/alignment.csv').open() as f, (DATA/'placement/openings.csv').open() as g:
            pairs = list(zip(csv.DictReader(f), csv.DictReader(g), strict=True))
        self.assertEqual(len(pairs), 320)
        controls = {}
        for cohort in r.COHORTS:
            with (DATA/cohort/'results.csv').open() as f:
                controls.update({x['seed']: x for x in csv.DictReader(f) if x['arm'] == 'combined'})
        for i, (x, y) in enumerate(pairs):
            self.assertEqual([x[k] for k in ('seed', 'field', 'dx', 'dy')],
                             [y[k] for k in ('seed', 'field', 'dx', 'dy')])
            self.assertEqual(int(x['dx'])+2*int(x['dy']), i % 4)
            self.assertEqual((int(x['pairs']), int(x['shared_patch'])), (254, 127))
            self.assertEqual(int(x['indexed_shared_patch']), 0 if i%2 else 127)
            if i%4 == 0:
                row = controls.pop(x['seed'])
                self.assertEqual((row['prefix_sha256'], row['at2400'], row['at4800']),
                                 (y['prefix_sha256'], y['active1'], y['active2']))
        self.assertEqual(controls, {})

    def test_interventions(self):
        for cohort in r.COHORTS:
            parent = DATA/cohort
            for kind in ('challenge', 'individuals', 'histories'):
                folder = parent/kind
                if folder.exists():
                    self.assertEqual(audit.audit(parent, cohort, folder, kind),
                                     json.loads((folder/'audit.json').read_text()))

    def test_physics(self):
        with tempfile.TemporaryDirectory() as work:
            exe = r.build(Path(work), 'main', 'checks.cpp')
            result = subprocess.check_output([exe], text=True)
            self.assertIn('57344 site updates, 96 harvests passed', result)
