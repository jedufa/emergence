"""Tests of attribution, topology, true differences and the conditional schedules."""
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin_link import (
    trace as t, difference as d, analyze, cohort, history, run, triangle)


def graph():
    v=dict.fromkeys(t.layout(4),0)
    v.update({("input",0):-1,("edge",1,0):-2,("edge",2,1):1,("edge",2,0):3,("motor",2,0):1})
    return v


class LinkTest(unittest.TestCase):
    def test_difference_including_saturation(self):
        g=graph()
        self.assertTrue(d.favorable(g))
        self.assertEqual(cohort.compare(g,(0,1,2)),1)
        for readings in ((8,20,19),(30,99,108),(9,9,9),(2314,1786,812),(2300,2100,1400)):
            h=t.reconstruct(g,4,readings)
            self.assertEqual(h[2],min(readings[2],1023)-min(readings[1],1023))

    def test_not_just_any_deep_path(self):
        g=graph()
        g["edge",2,0]=0
        self.assertTrue(t.present(g,(0,1,2)))
        self.assertEqual(cohort.deep(g,4),1)
        self.assertFalse(d.favorable(g))
        self.assertEqual(cohort.compare(g,(0,1,2)),0)
        g["edge",1,0]=0
        self.assertFalse(cohort.deep(g,4))

    def test_other_sensor_and_motor_directions(self):
        g=graph()
        g["input",0]=1
        self.assertEqual(d.detector(d.pattern(g)),-1)
        self.assertFalse(d.favorable(g))
        g["motor",2,5]=3
        self.assertTrue(d.favorable(g))
        g["input",2]=1
        self.assertFalse(d.favorable(g))

    def test_accept_permuted_addresses_and_exclude_leakage(self):
        g=dict.fromkeys(t.layout(5),0)
        g.update({("input",1):1,("edge",2,1):-1,("edge",4,2):-1,("edge",4,1):-1,
                  ("motor",4,5):-3,("edge",3,1):1})
        self.assertEqual(cohort.compare(g,(1,2,4)),1)
        g["edge",4,3]=1
        self.assertEqual(cohort.compare(g,(1,2,4)),0)

    def test_exact_cancellation(self):
        g=graph()
        a=t.Material(4,g,{})
        b=t.Material(4,{k:-x for k,x in g.items()},{})
        z=t.express([a,b])
        self.assertEqual(set(z.values()),{0})
        self.assertFalse(t.present(z,(0,1,2)))
        self.assertFalse(cohort.deep(z,4))

    def test_masking_schedule(self):
        chosen=(0,1,2)
        jobs=[(f,*job) for f in run.FIELDS for job in analyze.treatments(f,chosen)]
        self.assertEqual(len(set(jobs)),189)
        self.assertEqual(sum(m=="cut" and s==t.SEED for s,m,_,_ in jobs),15)
        self.assertEqual(sum(m=="sham" for s,m,_,_ in jobs),1)
        self.assertEqual(sum(len(analyze.treatments(s,chosen,True)) for s in run.FIELDS),50)
        self.assertEqual(len(history.MODES),8)

    def test_driver_rejects_anchor_drift(self):
        with self.assertRaises(ValueError):
            triangle.replace_region("dup dup end","dup","end","x")
        with self.assertRaises(ValueError):
            triangle.replace_region("end begin","begin","end","x")

    def test_inheritance_date_not_genealogy(self):
        rows=[dict(uid=257,side=1,parent=1,donor=1),dict(uid=258,side=0,parent=257,donor=1),
              dict(uid=259,side=0,parent=258,donor=0),dict(uid=259,side=1,parent=2,donor=0)]
        self.assertEqual([r["uid"] for r in d.ancestry(rows,259,0)],[257,258,259])
        self.assertEqual([r["uid"] for r in d.ancestry(rows,259,1)],[259])


if __name__=="__main__":
    unittest.main()
