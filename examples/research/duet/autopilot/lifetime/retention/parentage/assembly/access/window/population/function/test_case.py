"""Mechanism selection and signed contribution controls."""
from types import SimpleNamespace
from unittest import TestCase
from . import case as c


def edit(uid, delay, tick, start=2):
    return SimpleNamespace(uid=uid, choice=start+delay+1, tick=tick, start=start)


class CaseTest(TestCase):
    def test_strict_both_ways(self):
        self.assertTrue(c.changes([5,2], [1,2], [-4,0]))
        self.assertFalse(c.changes([5,2], [1,2], [-3,0]))
        self.assertFalse(c.changes([5,2], [1,2], [-1,0]))
        self.assertFalse(c.changes([5,2], [1,1], [-4,0]))
        self.assertFalse(c.changes([5,2], [6,2], [-4,0]))

    def test_maximum_smaller_delay(self):
        groups = [[(10,110,{1:True}), (122,170,{2:True}), (180,300,{3:True})]]
        rows = [edit(1,80,100), edit(2,20,157), edit(3,30,285)]
        rank, u, v = c.strongest(groups, rows, dict.fromkeys([1,2,3], ('A','B')))
        self.assertEqual((rank[:3],u.uid,v.uid), ((-20,122,110),1,2))
        rows[0] = edit(1,15,100)
        rank, u, v = c.strongest(groups, rows, dict.fromkeys([1,2,3], ('A','B')))
        self.assertEqual((rank[:3],u.uid,v.uid), ((-20,180,170),2,3))

    def test_tied_peak_uses_earliest_decision(self):
        groups = [[(10,100,{1:True,2:False}), (110,210,{3:True})]]
        rows = [edit(1,40,90), edit(2,40,75), edit(3,50,175)]
        _, u, v = c.strongest(groups, rows, dict.fromkeys([1,2,3], ('A','B')))
        self.assertEqual((u.uid,v.uid),(2,3))
