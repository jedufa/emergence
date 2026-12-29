"""Reconcile immutable evidence and exercise the decisions on small fixtures."""
from fractions import Fraction
from math import comb
import unittest

from . import generate as g, report as r


def row(seed, arm, present):
    ticks = r.SPAN if present else 1
    return [seed, arm, ticks, int(present), 1, g.TICK, ticks, 0, int(not present), 0, 0]


def text(rows):
    return ','.join(g.FIELDS)+'\n'+''.join(','.join(map(str,x))+'\n' for x in rows)


class Fork(unittest.TestCase):
    def test_primary(self):
        rows = [row(g.START+i,j,i==6 or (i<6 and j==0)) for i in range(8) for j in (0,1)]
        test = r.summarize(r.paired(text(rows),8))['presence']
        self.assertEqual((test['wins'],test['losses'],test['both'],test['neither']), (6,0,1,1))
        self.assertEqual(test['p'], 1/32)
        self.assertTrue(test['passes'])
        for x in rows:
            x[1] = 1-x[1]
        rows.sort()
        opposite = r.summarize(r.paired(text(rows),8))['presence']
        self.assertEqual(opposite['p'], test['p'])
        self.assertFalse(opposite['passes'])

    def test_ties(self):
        rows = [row(g.START,j,False) for j in (0,1)]
        test = r.summarize(r.paired(text(rows),1))['presence']
        self.assertEqual(test['p'],1)
        self.assertFalse(test['passes'])

    def test_bad_rows(self):
        raw = [row(g.START,j,True) for j in (0,1)]
        for field in ('id','reverted','ticks','births','steps','edited','peak','peak_tick'):
            broken = [v.copy() for v in raw]
            broken[1][g.FIELDS.index(field)] += 1
            with self.assertRaises(ValueError,msg=field):
                r.paired(text(broken),1)
        with self.assertRaises(ValueError):
            r.paired(text(raw[:1]),1)

    def test_reference(self):
        slots = (g.HERE/'population.csv').read_text()
        original = (g.HERE/'original.csv').read_text()
        baseline = r.baseline(slots,original)
        self.assertEqual((baseline['slot'],baseline['source_slot']), (205,136))
        self.assertEqual(baseline['edit'], dict(bit=64, cue=-1, field='rise',
                                                state=2, before=0, after=2))
        hist = baseline['original']
        self.assertEqual((hist['terminal'],hist['peak'],hist['peak_tick'],hist['steps']),
                         (5,19,261729,11026))
        with self.assertRaises(ValueError):
            r.baseline(slots.replace(baseline['code'],baseline['source_code']),original)
        with self.assertRaises(ValueError):
            r.baseline(slots,original.replace('11026','11025'))

    def test_recompute(self):
        result = r.report()
        test = result['presence']
        self.assertEqual(result['pairs'],4096)
        self.assertEqual(test['wins']+test['losses']+test['both']+test['neither'],4096)
        n = test['wins']+test['losses']
        tail = sum(comb(n,k) for k in range(min(test['wins'],test['losses'])+1))
        self.assertEqual(test['p'],float(min(1,Fraction(2*tail,2**n))))


if __name__ == '__main__':
    unittest.main()
