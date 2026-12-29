"""Diploid combination, counter, accounting and offline evidence checks."""
from pathlib import Path
from random import Random
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from examples.research.duet.d4 import segregation as s


def strand(left,weight):
    b = [0]*22
    if left:
        b[0] = 1
    else:
        b[10],b[19] = 1,-1
    b[17] = weight
    return tuple(b)


class Segregation(unittest.TestCase):
    def test_all_multiplicities(self):
        a = strand(True,2),strand(True,1)
        for n,weights in enumerate([(-2,-2),(-1,-2),(0,-2),(0,-1),(0,0)]):
            b = tuple(strand(False,v) for v in weights)
            self.assertEqual((s.kind(*a),s.kind(*b)),(0,0))
            self.assertEqual(s.choices(a,b),tuple(i<n for i in range(4)))
            self.assertEqual(sum(s.choices(b,a)),n)

    def test_independent_comparison(self):
        rng = Random(23)
        for _ in range(500):
            a,b = [[rng.choice([-2,-1,0,0,0,1,2]) for _ in range(22)] for _ in range(2)]
            old = s.origins.comparator.circuit([x+y for x,y in zip(a,b)],2)
            self.assertEqual(s.kind(a,b),old)

    def test_key_and_partition(self):
        for tick in (1,777,50000,57600):
            key = s.origins.key(7,tick)
            for uid in (300,1024,180000):
                self.assertEqual(s.bits(7,tick,uid),s.origins.fold(s.origins.draw(key,0x71cf02,uid,0))&3)
        x = dict(matings=6,chosen=4,acquired=3,retained=2,lost=2,gained=1)
        s.validate(x)
        for change in (dict(matings=4),dict(lost=0),dict(chosen=2),dict(acquired=0)):
            with self.assertRaises(ValueError):
                s.validate({**x,**change})

    def test_public(self):
        folder = s.r.HERE/'data/segregation'
        report = s.check(folder)
        self.assertEqual(report,s.r.assist.load(folder/'summary.json'))
        for x in report.values():
            self.assertEqual(sum(x['distribution']),x['matings'])
            self.assertEqual(sum(i*n for i,n in enumerate(x['distribution'])),4*x['expected'])
            self.assertEqual(x['acquired'],x['chosen']+x['gained']-x['lost'])
        for name in ('choices.csv','development.csv'):
            self.assertFalse(set(s.audit.rows(folder/name)[0])&{'seed','id','uid','parent_id','slot'})


if __name__=='__main__':
    unittest.main()
