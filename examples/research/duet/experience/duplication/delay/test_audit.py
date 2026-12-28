"""Small adversarial tests of the offline delay audit against published cases."""
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.delay import analyze as a, energy, trace


class AuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = a.read(HERE/'data/main.csv')
        cls.signed = next(r for r in cls.rows if r['arm']=='delay' and r['normal_active'])
        cls.sham = next(r for r in cls.rows if r['arm']=='sham' and r['normal_active'])

    def test_ordinary_or_sham_cannot_use_timing(self):
        for arm in ('ordinary','sham'):
            row=next(r for r in self.rows if r['arm']==arm and r['samples'])
            with self.assertRaises(ValueError):
                a.audit_row(dict(row,timing=1))

    def test_price(self):
        with self.assertRaises(ValueError):
            a.audit_row(dict(self.signed,extra=9*self.signed['exposure']+1))

    def test_flat_negative_control(self):
        with self.assertRaises(ValueError):
            a.audit_row(dict(self.sham,flat_sha256='0'*64))

    def test_illegal_edit(self):
        with self.assertRaises(ValueError):
            a.audit_row(dict(self.signed,edits=self.signed['eligible']+1))

    def test_switch_overcount(self):
        with self.assertRaises(ValueError):
            a.audit_row(dict(self.signed,changed=self.signed['samples']+1))

    def test_zero_and_exact_threshold(self):
        for n,k,flag in ((0,0,0),(101,1,0),(100,1,1),(99,1,1)):
            with self.subTest(n=n):
                v=energy.indicators(dict(self.signed,samples=n,changed=k))
                self.assertEqual(v['changed_1pct'],flag)

    def test_sign_test(self):
        zero=[0]*96
        self.assertEqual(a.exact(zero,zero,'test')['adjusted'],'1')
        self.assertEqual(a.exact([1]*7+zero[7:],zero,'test')['adjusted'],'0.03125')
        self.assertEqual(a.exact(zero,[1]*7+zero[7:],'test')['favorable'],0)

    def test_altered_native_choice(self):
        example=json.loads((HERE/'data/decisions.json').read_text())['records'][0]
        with self.assertRaises(ValueError):
            trace.decode(dict(example,choice=(example['choice']+1)%7),False)


if __name__=='__main__':
    unittest.main()
