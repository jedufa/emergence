"""Tests for reversal denominators, chronological replay, and simple rivals."""
import json
from itertools import permutations
import unittest

from . import run as r

s = r.s


class Tests(unittest.TestCase):
    def test_domain(self):
        for k in (1,2):
            values = [sum(s.replay(s.table(k,c),row) for row in r.r.schedules('train'))
                      for c in range((k+k*k)**k)]
            if values:
                expected = json.loads((s.HERE/'selected.json').read_text())[str(k)]
                self.assertEqual((max(values),values.index(max(values)),sum(values)),
                                 (expected['net'],expected['code'],expected['sum_over_specifications']))

    def test_saturated_clock(self):
        # Account for the 864 five-state ties by constructing distinct
        # retry-three encodings. The independent enumeration counts all ties.
        codes = set()
        for a,b,c,d in permutations(range(1,5)):
            def encode(v):
                return sum(digit*30**j for j,digit in enumerate(v))
            def gather(good):
                return 5+5*a+good
            v = [0]*5
            v[0],v[a],v[b],v[c] = gather(0),b,c,0
            for extra in range(30):
                v[d] = extra
                codes.add(encode(v))
            for u,w in ((0,d),(d,0),(d,d)):
                for z in (0,d):
                    v[0],v[c],v[d] = gather(u),w,gather(z)
                    codes.add(encode(v))
        recorded = json.loads((s.HERE/'selected.json').read_text())['5']
        self.assertEqual((len(codes),min(codes)),(recorded['tied'],recorded['code']))
        self.assertTrue(all(set(s.sample(s.table(5,m)).values())=={3} for m in codes))

    def test_wait(self):
        # At time zero good does not count as a recovery. A transition
        # ending without a gather remains an event but has no delay.
        row = [(0,x,0,0) for x in (1,0,1,1,1,1,0,1)]
        seq = r.reference(3,row)
        counts, delays = r.analyze(row,seq)
        self.assertEqual((counts[-3],counts[-2],delays),(1,2,[3]))
        self.assertEqual(counts[1],sum((-1 if not a else 4 if x[1] else -8)
                                      for x,a in zip(row,seq,strict=True)))

    def test_report(self):
        out = json.loads((s.HERE/'results.json').read_text())
        for name,value in out.items():
            rows = value['rows']
            for k,ref in (('local1','rest'),('local2','permanent'),('local4','retry3'),('local5','retry3')):
                self.assertIn(ref,rows[k]['same_actions'])
            self.assertEqual(rows['local4']['events']==0,name=='stationary')
            if name in ('packets','blocks','transposed','parity'):
                self.assertEqual(rows['local4']['net'],60*512)
