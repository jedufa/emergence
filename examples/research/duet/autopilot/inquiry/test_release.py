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
from .paths import timing, reading


class PublishedEvidence(unittest.TestCase):
    @patch('inquiry.paths.brief',side_effect=lambda n:dict(end=n))
    def test_partner_identity_and_no_first_mating(self, _):
        def arm(t,uid):
            mate = dict(tick=t,mate=uid) if t else None
            return dict(family=dict(a=dict(first_mating=mate)),target=dict(a=1,b=2),
                        bystanders=dict(uids=[3]),branch=3)
        m = dict(parent='a',tick=77)
        for uid,known in [(2,True),(3,True),(9,False)]:
            row = timing(m,arm(77,uid),arm(80,uid))
            self.assertEqual(row['same_prior_partner'],known)
            self.assertEqual(row['same_id_delay'],3)
        self.assertIsNone(timing(m,arm(76,3),arm(76,3))['same_id_delay'])
        self.assertIsNone(timing(m,arm(77,3),arm(0,0))['same_id_delay'])
        self.assertFalse(timing(m,arm(77,2),arm(80,3))['same_prior_partner'])

    @patch('inquiry.paths.brief',side_effect=lambda n:dict(end=n))
    def test_reciprocal_switch_requires_fixed_physical_balance(self, _):
        def arm(e,r,n):
            return dict(receipt=dict(after_b=e,sensor_b=r),branch=n)
        ops = dict(sham=arm(35,35,3),sham_sense_b=arm(35,50,0),
                   refund_b=arm(50,50,0),refund_b_sense_b=arm(50,35,2))
        pair = dict(parent='b',paid='sham',free='refund_b')
        self.assertTrue(reading(pair,ops.get)['both_flipped'])
        ops['sham_sense_b']=arm(35,50,8)
        self.assertFalse(reading(pair,ops.get)['both_flipped'])
        ops['sham_sense_b']=arm(50,50,0)
        self.assertRaises(ValueError,reading,pair,ops.get)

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
