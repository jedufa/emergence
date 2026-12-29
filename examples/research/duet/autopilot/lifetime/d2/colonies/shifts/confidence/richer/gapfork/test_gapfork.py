"""Frozen scope, evidence integrity and two-sided paired decision rule."""
from math import comb
import unittest

from . import generate as g, report as r


def example(j,seed,arm,alive):
    elapsed = g.SPAN if alive else 1
    return dict(pool=g.POOLS[j],id=g.START+g.COUNT*j+seed,reset=arm,
                ticks=elapsed,terminal=int(alive),peak=1,peak_tick=g.TICK,
                steps=elapsed,births=0,deaths=int(not alive),displaced=0,edited=0)


class GapFork(unittest.TestCase):
    def test_decision(self):
        for wins,passes in ((6,False),(7,True)):
            raw = [example(1,seed,arm,seed==7 or (seed<wins and not arm))
                   for seed in range(9) for arm in (0,1)]
            test = r.summarize(r.paired(g.POOLS[1],raw,9))['presence']
            self.assertEqual(test['p'],2/(2**wins))
            self.assertEqual(test['both'],1)
            self.assertEqual(test['neither'],8-wins)
            self.assertEqual(test['passes'],passes)
        opposite = [(raw[i+1],raw[i]) for i in range(0,len(raw),2)]
        self.assertFalse(r.summarize(opposite)['presence']['passes'])

    def test_bad_rows(self):
        raw = [example(0,0,arm,True) for arm in (0,1)]
        for field in ('id','pool','reset','ticks','births','peak','edited'):
            changed = [x.copy() for x in raw]
            changed[1][field] += 1
            with self.assertRaises(ValueError,msg=field):
                r.paired(g.POOLS[0],changed,1)

    def test_first_resident(self):
        cells = list(r.prior.decode((g.HERE/'population.csv').read_text(),g.SLOTS))
        for j,pool in enumerate(g.POOLS):
            group = cells[256*j:256*(j+1)]
            start = r.baseline(pool,group)
            self.assertEqual(start['strong'],(2,6)[j])
            self.assertEqual(start['site'],(22,46)[j])
            self.assertEqual(start['bits'],j+1)
            self.assertEqual(start['natural'],('reset','retain')[j])
            start['resident']['tagged']=0
            with self.assertRaises(ValueError):
                r.baseline(pool,group)

    def test_results(self):
        result = r.report()
        for rec in result['pools'].values():
            self.assertEqual(rec['pairs'],2048)
            test = rec['presence']
            n = test['wins']+test['losses']
            self.assertEqual(n+test['both']+test['neither'],2048)
            tail = sum(comb(n,k) for k in range(min(test['wins'],test['losses'])+1))
            self.assertEqual(test['p'],min(1,2*tail/(1<<n)))
            self.assertEqual(test['difference'],(test['wins']-test['losses'])/2048)


if __name__ == '__main__':
    unittest.main()
