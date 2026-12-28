"""Reproduction tests using a synthetic record, without dispatching simulation."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib

import pilot
from .release import compact, record


class PublishedEvidence(unittest.TestCase):
    def test_compact_keeps_nulls_and_alternate_failures(self):
        event = dict(uid=3,tick=5,a=1,b=2,copies=0,pedigree=0)
        row = dict(seed=21,group='transmitted',classification='No endpoint flip',hit=False,
                   stable=False,ends={'sham':4},event=event)
        self.assertEqual(compact(row)['uid'],3)
        self.assertNotIn('repeats',compact(row))
        repeat = dict(field=33,ends={'sham':0},match=False)
        row.update(hit=True,probes=[],relays={},repeats=[repeat])
        self.assertEqual(compact(row)['repeats'],[repeat])

    def test_evidence_tamper_no_overwrite_and_read_only_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'survey').mkdir()
            f = root/'survey/7.z'
            f.write_bytes(zlib.compress(b'example'))
            for name,data in [('audit',dict(checks={})),('report',dict(summary={},cases=[])),
                              ('receipt',dict(files={'report.json':'a','audit.json':'b'},survey='c')),
                              ('plan',dict(first=1))]:
                (root/(name+'.json')).write_text(json.dumps(data))
            target = root/'release.json'
            with patch('inquiry.release.run',side_effect=lambda *a,**k:dict(status='verified')) as audit:
                record(root,1,write=target)
                self.assertRaises(FileExistsError,record,root,1,write=target)
                f.write_bytes(zlib.compress(b'example',1))
                self.assertTrue(record(root,1,compare=target)['compared_to_release'])
                f.write_bytes(zlib.compress(b'changed'))
                self.assertRaisesRegex(ValueError,'differs',record,root,1,compare=target)
                self.assertTrue(all(call.kwargs==dict(audit=True) for call in audit.call_args_list))

    def test_compare_does_not_launch(self):
        with patch('pilot.run',side_effect=AssertionError), patch('inquiry.release.record',return_value={}) as op:
            with redirect_stdout(StringIO()):
                pilot.main(['compare','study'])
            self.assertEqual(op.call_args.kwargs['compare'],pilot.ROOT/'fieldwork/fresh/release.json')
