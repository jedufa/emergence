"""Small death-order examples, exhaustive toy controls and frozen-panel accounting."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from . import price as p


class PriceTests(unittest.TestCase):
    def play(self,tape,h=0,w=0):
        worlds=[[(q,bool(paid),False,False) for q,paid in tape]]
        paths=p.traces(worlds,p.signed_rule('switch',0))
        return dict(zip(p.COLUMNS,p.charge(paths,h,w),strict=True))

    def test_write_death(self):
        r=self.play([(0,0),(2,1)],w=54)
        self.assertEqual((r['survived'],r['ticks'],r['writes'],r['write_deaths']),(0,1,1,1))
        self.assertEqual(r['net16'],-64*16)
        self.assertEqual(self.play([(0,0),(2,1)],w=53)['net16'],(-63+6)*16)
        self.assertEqual(self.play([(0,0)],w=60)['net16'],-70*16)

    def test_hardware_death_prevents_write(self):
        r=self.play([(2,0)]*27+[(0,0),(2,1)],h=16,w=20)
        self.assertEqual((r['ticks'],r['survived'],r['writes'],r['write_deaths']),(28,0,0,0))
        self.assertEqual((r['net16'],r['cost16']),(-65*16,28*16))
        with self.assertRaises(ValueError):
            self.play([(0,1)],h=96)

    def test_coupled_schedules(self):
        slow=list(p.tapes(1))
        fair=list(p.tapes(8))
        self.assertEqual(len(fair),128)
        for i in range(0,128,4):
            for t in range(384):
                x=[row[t] for row in slow[i:i+4]+fair[i:i+4]]
                self.assertEqual(len({(q,r) for q,paid,r,_ in x}),1)
                self.assertEqual(sum(v[1] for v in x),0 if x[0][0]==1 else 4)
                self.assertTrue(not x[0][-1] or x[4][-1])
                self.assertEqual(x[0][2],t>0 and slow[i][t-1][0]==1)

    def test_tiny_oracle(self):
        # Independent row generator by possible transitions at each observable edge.
        rows=set()
        for mask,bits in product((0,1,3,4,6,7),product((0,1),repeat=6)):
            row=tuple(((mask>>j)&1,bits[2*j],bits[2*j+1] if j!=1 and (mask>>j)&1 else 0)
                      for j in range(3))
            rows.add(row)
        self.assertEqual(len(rows),104)
        sample=[world[:7] for world in list(p.tapes(1))[:4]]
        scores=[p.charge(p.traces(sample,(0,table)),0,0)[-1]//16 for table in product(rows,repeat=2)]
        with TemporaryDirectory() as tmp:
            exe=Path(tmp)/'rivals'
            subprocess.run(['g++','-std=c++17',p.HERE/'oracle.cpp','-o',exe],check=True)
            data=p.oracle(exe,sample)
        self.assertEqual(data['best'],max(scores))
        self.assertEqual(data['ties'],scores.count(max(scores)))
        self.assertEqual(data['positive'],sum(x>0 for x in scores))

    def test_saved_panel(self):
        raw=(p.HERE/'results.json').read_bytes()
        record=json.loads(raw)
        audit=json.loads((p.HERE/'audit.json').read_bytes())
        self.assertEqual(audit['results'],sha256(raw).hexdigest())
        self.assertEqual(record['plan'],sha256((p.HERE/'PLAN.md').read_bytes()).hexdigest())
        self.assertEqual(audit['lives'],81*128*2*len(p.PRICES))
        weights=[list(record['labels'].values()).count(j) for j in range(4)]
        self.assertEqual(weights,[22,21,22,16])
        for env in ('slow','unpredictable'):
            d=record[env]
            for (h,w),v in zip(p.PRICES,d['grid'],strict=True):
                self.assertEqual(v['tracker'],p.weighted(v['switch'],weights))
                self.assertEqual(v['margin16'],v['tracker'][-1]-16*81*d['oracle']['best'])
                for arm in ('tracker','blind_flip','blind_hold'):
                    l,z,t,s,a,r,b,g,bad,u,k,c,n=v[arm]
                    self.assertEqual(l,81*128)
                    self.assertTrue(0<=z<=l-k and 0<=b<=r<=81*d['opportunities']['returns'])
                    self.assertTrue(0<=a<=s<=81*d['opportunities']['signed'])
                    self.assertEqual(c,h*t+16*w*u)
                    self.assertEqual(n,16*(8*(g-2*bad)-g-t)-c)
