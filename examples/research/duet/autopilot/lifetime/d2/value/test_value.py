"""A charge-sensitive contrast and matched decision denominators."""
import copy
import json
import unittest

from . import run as r


class ValueTests(unittest.TestCase):
    def test_energy(self):
        for good in (0,1):
            for x in range(7):
                for y in range(7):
                    a,b = [r.effect(i,j,good,6,True) for i,j in ((x,y),(y,x))]
                    for field in ('net_hits','binary_energy'):
                        self.assertEqual(a[field],-b[field])
                    self.assertEqual(a['tied_change'],x!=y)
                    if x==5 and y==0:
                        self.assertEqual(a['binary_energy'],5 if good else -7)
                    if x in (1,2,3,4) or y in (1,2,3,4):
                        self.assertEqual(a['binary_energy'],0)

    def test_match(self):
        d = dict(before=32,site=10,health=4,fee=0,stock=16,features=[0]*16)
        self.assertEqual(r.match(d,d),2)
        self.assertEqual(r.match(d,dict(d,site=11)),1)
        self.assertEqual(r.match(d,dict(d,before=33)),1)
        self.assertEqual(r.match(d,dict(d,before=31)),0)

    def test_window(self):
        cases = [list(r.groups(t,24,32,'32')) for t in range(72)]
        for label,start in (('window1',24),('window2',56)):
            self.assertEqual([i for i,groups in enumerate(cases) if label in groups],
                             list(range(start,start+16)))

    def test_conservation(self):
        result = json.loads((r.HERE/'results.json').read_text())
        r.validate(result)
        duplicate = copy.deepcopy(result)
        duplicate['rows']['switch']['all']['total']['changed'] += 1
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            r.validate(duplicate)
