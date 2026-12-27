"""Negative and constructive checks on the historical and matched-gather controls."""
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin_link import (
    allocate as a, all_births as walk, persistence, history, trace as t)
from examples.research.duet.experience.crosscheck.test_diploid_oracle import draws


class AssignmentTest(unittest.TestCase):
    def group(self,shuffled):
        key=13,27,shuffled
        base=dict.fromkeys(a.BINS,0)
        base.update(seed=13,field=27,shuffled=shuffled,decisions=9,aligned=6,pairable=5)
        # One group. Five cells with equal potential, two spoil, two gathers.
        data=dict(base,size=5,groups=1,mixed=1,gathers=2,available=14,before=14,
                  changed=2*shuffled,after=0 if shuffled else 14,bad_after=shuffled,numerator=14)
        return [base,data],key

    def test_exact_conditional_mean(self):
        cells=[7,7,7,-7,-7]
        values=[sum(combo) for combo in combinations(cells,2)]
        exact=Fraction(sum(values),len(values))
        for mode in (0,1):
            result=a.validate_bins(*self.group(mode))
            self.assertEqual(result["expected"],exact)
            self.assertEqual(result["per_gather"],(14-exact)/2)

    def test_reject_inconsistent_swaps(self):
        for mode,bad in [(1,dict(changed=3)),(1,dict(changed=0)),(1,dict(after=1)),
                         (1,dict(numerator=91)),(0,dict(bad_after=1,after=0)),
                         (0,dict(mixed=2)),(1,dict(size=4))]:
            data,key=self.group(mode)
            data[-1].update(bad)
            with self.assertRaises(ValueError):
                a.validate_bins(data,key)

    def test_negative_control_and_schedules(self):
        self.assertEqual(persistence.PERIODS,(2,1,3,0))
        self.assertEqual(len({(s,f,p) for s in a.SEEDS for f in a.FIELDS
                               for p in persistence.PERIODS}),96)
        self.assertTrue(set(a.FIELDS).isdisjoint(a.run.FIELDS))
        self.assertEqual(len(set(a.SEEDS)),4)
        self.assertEqual(len(set(history.MODES)),8)

    def test_point_changes_in_the_physical_tape(self):
        origins=[(u,h) for u,h in walk.FOCAL.values()]
        for ((name,(u,h)),when) in zip(walk.FOCAL.items(),history.STEPS[1:6],strict=True):
            tick=when-1
            g=t.Material(4,dict.fromkeys(t.layout(4),0),{})
            child,_=t.update(g,tick,u,h)
            self.assertEqual(child.tag[name],(u,h))
            self.assertEqual((t.reduce(t.xor,draws(t.key(tick),0x71cf02,u))>>h)&1,1)
        self.assertEqual(child.values["motor",0,3],-1)
        self.assertEqual(child.values["edge",2,0],1)
        self.assertFalse(walk.has_all(child))
        child.tag.update(walk.FOCAL)
        self.assertTrue(walk.has_all(child))
        child.tag["edge",2,0]=origins[0]
        self.assertFalse(walk.has_all(child))


if __name__=="__main__":
    unittest.main()
