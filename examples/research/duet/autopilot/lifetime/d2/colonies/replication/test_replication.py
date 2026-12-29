"""Small checks. Rebuilding the populations is a separate explicit command."""
import json
import unittest

from . import generate as g
from . import report as r


class Replication(unittest.TestCase):
    def test_equal_offer_cycles(self):
        for cycle, pattern in zip(g.CYCLES, ('FFBFFBFB','FFFFFBBB','FFFFFBFFFFFBBBBB')):
            clock = ''.join('F'+'B'*k for k in cycle)
            self.assertEqual(clock,pattern*(64//len(pattern)))
            self.assertEqual(clock.count('F'),40)
            self.assertEqual(clock.count('B'),24)
        self.assertEqual([sum(k>0 for k in c) for c in g.CYCLES],[24,8,8])

    def test_draw_and_missing(self):
        self.assertFalse(r.passes(-1))
        self.assertFalse(r.passes(0))
        got = sum(r.passes(i) for i in range(1<<18)
                  if i%8 not in (2,5) and (i//8)%8 not in (2,5))
        self.assertEqual(got,800)

    def test_seed_ranges(self):
        bases = (98255150000,41891380000,55172900000,59571130000,81385000000,93991300000)
        old = {base+i for i in range(128) for base in bases}
        new = {base+g.START+i for i in range(g.COUNT) for base in bases+(92615730000,)}
        self.assertFalse(old & new)
        self.assertEqual(len(new),7*g.COUNT)

    def test_intervals(self):
        self.assertAlmostEqual(r.lower(1,10,.025),1-.975**.1)
        self.assertAlmostEqual(r.lower(10,10,.025),.025**.1)
        self.assertAlmostEqual(r.exact(0,512)[1],1-(.05/16)**(1/512))
        c = r.contrast([True]*5+[False],[False]*6)
        self.assertEqual(c['wins'],5)
        self.assertEqual(c['exact_sign'],.0625)
        self.assertEqual(c['adjusted'],.25)
        self.assertEqual(r.contrast([True],[True])['exact_sign'],1.)

    def test_published_results(self):
        data = r.report(r.HERE/'pools.csv')
        expected = json.loads((r.HERE/'results.json').read_text())
        def compare(a,b):
            if isinstance(a,dict):
                self.assertEqual(set(a),set(b))
                for k,v in a.items():
                    compare(v,b[k])
            elif isinstance(a,list):
                self.assertEqual(len(a),len(b))
                for x,y in zip(a,b):
                    compare(x,y)
            elif isinstance(a,float):
                self.assertAlmostEqual(a,b,delta=max(1e-18,abs(a)*1e-11))
            else:
                self.assertEqual(a,b)
        compare(data,expected)
        for group in data['contrasts'].values():
            self.assertEqual(sum(group[k] for k in ('wins','losses','both','neither')),512)
        for group in data['arms'].values():
            self.assertEqual(group['passing']+group['extinct']+group['misses'],512)
