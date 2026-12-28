"""Reproduction counts, upper boundary and matching weights."""
from . import descent as d
import unittest


class Checks(unittest.TestCase):
    def test_double_grandchild(self):
        children = {7:[8,9,11],8:[10],9:[10]}
        families = {8:(7,5),9:(3,7),10:(8,9),11:(8,7)}
        carrier = {8:True,9:False,11:True}
        self.assertEqual(d.endpoints(7,3,children,carrier),(1,2,1,1))
        self.assertEqual(d.chronological(7,3,families,carrier),(1,2,1,1))
        self.assertEqual(d.endpoints(8,1,children,carrier),(0,0,0,0))
        self.assertEqual(d.endpoints(15,100,children,carrier),(0,0,0,0))

    def test_unmatched_and_weights(self):
        rows = {i:dict(pairs=x,options=2,carrier=c) for i,(x,c) in
                enumerate([(1,0),(1,1),(1,1),(2,0),(2,0),(2,1),(3,1)])}
        groups = d.strata(rows,'pairs')
        self.assertEqual(groups,[[[0],[1,2]],[[3,4],[5]]])
        report = d.contrast(groups,{i:(int(i in (0,1,3)),)*4 for i in rows})
        self.assertEqual(report['parent']['control_mean'],'5/6')
        self.assertEqual(report['parent']['difference'],'-1/2')
        self.assertEqual(report['parent']['leave_one_out'],['-1/2','-1/2'])
        self.assertIsNone(d.contrast([],{}))

    def test_replay(self):
        d.verify()
