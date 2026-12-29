"""Portable checks on the two-reading assay. No simulations or new assignments."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from . import functional as f, run as r


class FunctionalEvidence(unittest.TestCase):
    parent = r.HERE/'data/discovery/structure'
    evidence = r.HERE/'data/discovery/functional'

    def test_published(self):
        for cohort in ('discovery', 'replication'):
            source = r.HERE/'data'/cohort/'structure'
            work = source.parent/'functional'
            verified = f.check(source, cohort, work, aggregates=cohort=='replication')
            self.assertEqual(verified, json.loads((work/'audit.json').read_text()))
            self.assertEqual(verified['assigned'], 64)
            if (work/'alt-receipt.json').is_file():
                self.assertEqual(verified, f.check(source, cohort, work, 'alt-receipt.json', aggregates=True))

    def test_opposite_examples(self):
        samples = json.loads((self.evidence/'examples.json').read_text())
        for uid, expected in ((173268, [5,0,0]), (170139, [0,5,5])):
            x, = [s for s in samples if s['uid']==uid and not s['phase'] and not s['shift']]
            self.assertEqual([x[k] for k in ('gain','omission','loss')], expected)
            f.replay(x)
            x['private'][0][0] += 1
            with self.assertRaises(ValueError):
                f.replay(x)

    def test_bad_receipts(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            for file in ('functional.csv','endpoints.csv','examples.json','receipt.json'):
                shutil.copyfile(self.evidence/file, work/file)
            path = work/'receipt.json'
            original = json.loads(path.read_text())
            for key in ('parent','driver','binary','sources','cohort','design','functional.csv'):
                path.write_text(json.dumps({**original, key:'invalid'}))
                with self.assertRaises(ValueError):
                    f.check(self.parent,'discovery',work)

    def test_parent_ledger(self):
        with tempfile.TemporaryDirectory() as name:
            source = Path(name)
            shutil.copyfile(self.parent/'receipt.json',source/'receipt.json')
            path = source/'structure.csv'
            path.write_bytes((self.parent/'structure.csv').read_bytes()+b'\n')
            with self.assertRaises(ValueError):
                f.inputs(source,'discovery')
