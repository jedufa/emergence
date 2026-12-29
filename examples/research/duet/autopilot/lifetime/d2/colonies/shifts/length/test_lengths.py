"""Check the run tracker, the timing controls and evidence of periodic policies."""
import json
import unittest
from . import analysis as a, certify as cert
from .cycles import study as c
from .coverage import report as cv


class LengthTests(unittest.TestCase):
    def test_minimal(self):
        self.assertEqual(len(cert.LABELS),4)
        self.assertEqual({len(k)-1 for k in cert.LABELS},{6})
        for i,m in enumerate(a.REFS):
            self.assertTrue(a.equivalent(m,m))
            self.assertFalse(a.equivalent(m,a.REFS[i^1]))
            self.assertFalse(c.profile(m)[1])
            self.assertTrue(all(k==1 for row in a.repeated(m) for k in row))

    def test_real_cases(self):
        out=json.loads((a.g.HERE/'certificates.json').read_text())
        self.assertEqual((out['pools'],out['residents']),(2,68))
        for record in out['carriers']:
            v=record['code']
            self.assertTrue(a.exact(v))
            key,n=cert.canonical(cert.organism(v),0)
            self.assertEqual(n,record['reachable'])
            self.assertIn(key,cert.LABELS)

    def test_same_time(self):
        grid=c.tapes(52418823)
        for items in zip(*grid,strict=True):
            self.assertEqual([len(x) for x in items],[342]*3+[486]*3)
            self.assertEqual(len({tuple(z for z in tape if z[0]) for tape in items}),1)
        m=a.REFS[0]
        self.assertEqual(c.scalar(m,grid[3]),c.scalar(m,grid[3],True))
        self.assertEqual(c.scalar(m,grid[3])[0],sum(v for k,v in
            cv.conditional(m,grid[3]).items() if k.startswith('hit')))

    def test_cycle(self):
        machine=(((1,0,0),(0,1,1),(0,0,0)),
                 ((0,0,0),(0,2,2),(1,0,0)),
                 ((0,0,0),(0,0,0),(1,0,0)))
        self.assertEqual(c.profile(machine),([3],True))
        self.assertEqual(c.profile((((0,0,0),)*3,)),([1],False))
