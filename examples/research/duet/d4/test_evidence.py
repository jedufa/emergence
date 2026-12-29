"""Offline release checks. No new origins, historical edits or GPU jobs."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from . import audit, calibration, comparator, comparisons, describe, exceptions, feedback, meals
from . import garden_verify, structure, transplant, run as r

DATA = r.HERE/'data'


class D4Evidence(unittest.TestCase):
    def test_rebuilt_continuation(self):
        folder=DATA/'verification/rebuild'
        rec=r.assist.load(folder/'receipt.json')
        self.assertEqual(rec['results'],r.digest(folder/'results.csv'))
        # Keep the original receipt. Allow only the attested driver change.
        current=r.assist.load(folder/'parents-build.json')
        self.assertEqual(current,dict(rec,drivers=[r.digest(r.HERE/p) for p in
                                                  ('build.py','run.py','rebuild.py')]))
        self.assertEqual(rec['drivers'][0],'42218284d9686de7e352020ed36006fc1d49d86431a23b63a7bd5d0e40259663')
        self.assertEqual(rec['drivers'][1:],current['drivers'][1:])
        for k in ('dependencies','binaries'):
            a,b,c=rec[k]
            self.assertEqual(a,b)
            self.assertNotEqual(b,c)
        rows=audit.rows(folder/'results.csv')
        self.assertEqual(len(rows),4)
        self.assertEqual(rows,[rows[0]]*4)
        self.assertEqual(rec['parameters']['development_risk'],[144]*23+[0])
        self.assertEqual(rec['parameters']['challenge_risk'],0)
        self.assertEqual(rows[0]['ticks'],'72000')
        self.assertEqual(rows[0]['decisions'],'35890323')
        self.assertEqual(rows[0]['active'],'512')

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
                self.assertEqual(audit.audit(parent, cohort, folder, kind),
                                 json.loads((folder/'audit.json').read_text()))
            self.assertEqual(structure.audit(parent, cohort, parent/'structure'),
                             json.loads((parent/'structure/audit.json').read_text()))
            self.assertEqual(comparisons.compare(parent),
                             json.loads((parent/'comparisons.json').read_text()))

    def test_reciprocal_landscapes(self):
        for cohort in r.COHORTS:
            parent = DATA/cohort
            folder = parent/'transplant'
            self.assertEqual(transplant.check(parent, cohort, parent/'histories', folder),
                             json.loads((folder/'audit.json').read_text()))
            folder = parent/'exceptions'
            self.assertEqual(exceptions.check(parent, cohort, folder),
                             json.loads((folder/'audit.json').read_text()))

    def test_feedback_controls(self):
        for cohort in r.COHORTS:
            parent = DATA/cohort
            folder = parent/'feedback'
            self.assertEqual(feedback.check(parent, cohort, folder),
                             json.loads((folder/'audit.json').read_text()))
        for task, file in [('feedback', 'main-receipt.json'), ('structure', 'alt-receipt.json')]:
            folder = DATA/'discovery'/task
            self.assertEqual(json.loads((folder/file).read_text())['results'], r.digest(folder/(task+'.csv')))

    def test_feedback_mechanism(self):
        for cohort in r.COHORTS:
            parent = DATA/cohort
            self.assertEqual(meals.check(parent, cohort, parent/'meals'),
                             json.loads((parent/'meals/audit.json').read_text()))
        folder = DATA/'comparator'
        result = comparator.check(DATA/'discovery', folder)
        self.assertEqual(result, json.loads((folder/'audit.json').read_text()))
        self.assertEqual(result['row_without_gain'], [0,0])
        self.assertEqual(result['only_row'], [512,512])
        # Perturb the actual second-row self link, edge and motor orientation.
        case = json.loads((folder/'carrier.json').read_text())
        b = case['inputs']
        n = len(case['pre'])
        self.assertEqual(comparator.circuit(b,n), 2)
        for k, value, expected in [(21,1,0), (19,0,0), (17,b[12],1)]:
            changed = b.copy()
            changed[k] = value
            self.assertEqual(comparator.circuit(changed,n), expected)
        for key in ('factual','omitted'):
            row = case[key]
            self.assertEqual(row['state'][1], row['reading']-case['previous'])

    def test_inherited_survivors(self):
        for cohort, total, paid, stationary, risk in (
                ('pilot', 288769, 3683, 149759, 23519),
                ('discovery', 1282622, 18724, 651799, 123454)):
            counts = garden_verify.check(DATA/cohort/'garden')
            self.assertEqual((counts['decisions'], counts['paid'], counts['stationary_decisions'],
                              counts['stationary_risk']), (total, paid, stationary, risk))

    def test_wrong_early_loss_and_hazard(self):
        for cohort in r.COHORTS:
            parent = DATA/cohort
            base = {x['seed']:x for x in audit.rows(parent/'results.csv') if x['arm']=='combined'}
            records = audit.rows(parent/'histories/histories.csv')
            early = next(x for x in records if x['status']=='lost_before_fork')
            late = next(x for x in records if x['test']=='remap')
            for x, change in [(early, dict(status='observed')), (late, dict(risk='-1'))]:
                with self.assertRaises(ValueError):
                    audit.check_history(dict(x, **change), base[x['seed']])

    def test_physics(self):
        with tempfile.TemporaryDirectory() as work:
            exe = r.build(Path(work), 'main', 'checks.cpp')
            result = subprocess.check_output([exe], text=True)
            self.assertIn('57344 site updates, 96 harvests passed', result)
