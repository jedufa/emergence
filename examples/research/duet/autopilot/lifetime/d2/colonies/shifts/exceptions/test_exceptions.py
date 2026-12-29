"""Regression tests for the exception experiment and its causal claims."""
import csv
import json
import unittest
from . import assay as a, check, generate, life, preference, report
from .resistance import classify as c, fork
from .generate import HERE


class ExceptionTests(unittest.TestCase):
    def test_equal_until_information(self):
        for cases in (a.TWINS,preference.IRREGULAR):
            self.assertEqual(len(cases),64)
            for x,y,t,idx in cases:
                self.assertEqual(x[:t+1],y[:t+1])
                self.assertFalse(x[t][1])
                self.assertEqual([x[i][1]^y[i][1] for i in idx],[1,1,0,0,1,1])
                self.assertNotEqual(x[t+1][1],y[t+1][1])
                self.assertEqual(x[t+1][0],-x[t+2][0])

    def test_ignoring_is_not_required(self):
        for kind,bad in (('immediate',64),('ignore',0),('wait',0)):
            m=a.strategy(kind)
            r=a.paired(m,a.TWINS)
            self.assertEqual((r['both'],r['error_exception']),(64,bad))
            self.assertFalse(a.paired(m,a.TWINS,'silent')['both'])
            self.assertFalse(a.paired(m,a.TWINS,'unrelated')['both'])
        self.assertEqual(a.paired(a.strategy('skip'),a.TWINS)['eat'],0)

    def test_controls_and_abstention(self):
        self.assertEqual(check.scores('-'),(0,0))
        self.assertEqual(check.scores('0'*56),(-64*64,0))
        self.assertEqual(report.contrast([0]*256)['p'],1)
        self.assertFalse(report.contrast([1]*20+[-40])['passes'])
        self.assertFalse(report.contrast([1]*123+[-1]*90+[0]*43)['passes'])

    def test_timing_and_payment(self):
        for alt in (True,False):
            body=generate.driver(alt).split('void branch(')[1]
            self.assertIn('if(shock) paid=-paid;',body)
            self.assertEqual(body.count('x.sign=-x.sign;'),1)
            self.assertIn('x.first=false;',body)
            self.assertIn('cue==paid && grab',body)
            self.assertIn('x.gap=1+length(5);',body)

    def test_selected(self):
        keys=c.labels()
        for i,rec in json.loads((HERE/'natural.json').read_text()).items():
            code=rec['code']
            mask=8 if i=='9300204' else 24
            self.assertEqual(c.matched(code,keys)['mask'],mask)
            self.assertEqual(check.scores(code,tuple(check.markets(7312902)))[1],64)
            m=a.archive.machine(code,1)
            q=preference.diagnose(m,preference.IRREGULAR)
            self.assertEqual((q['keep_passed'],q['both'],q['swap_late']),(16,64,0))

    def test_real_opportunities(self):
        with (HERE/'life.csv').open() as f:
            rows=[{k:int(v) for k,v in x.items()} for x in csv.DictReader(f)]
        self.assertEqual(len(rows),160)
        self.assertEqual([r['tick'] for r in rows],list(range(261326,261486)))
        self.assertEqual([q['value'] for q in life.intervention(rows).values()],[7,9])
        self.assertEqual(sum(r['birth'] for r in rows),3)
        self.assertEqual(64+sum(r['net'] for r in rows)-3*64,66)

    def test_forks(self):
        for name in ('fork','later'):
            with (HERE/'resistance'/(name+'.csv')).open() as f:
                rows=[{k:int(v) for k,v in x.items()} for x in csv.DictReader(f)]
            truth=json.loads((HERE/'resistance'/(name+'.json')).read_text())
            self.assertEqual(fork.summary(rows,name=='later'),truth)
            with self.assertRaises(ValueError):
                fork.summary(rows[:-1],name=='later')
