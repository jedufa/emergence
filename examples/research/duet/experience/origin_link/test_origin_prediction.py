"""Directional exact test, grouped formulas, probe groups and independent schedules."""
from itertools import combinations
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin_link import (
    forecast, behavior, validation as valid, allocate, cohort, motors, trace as t)


class ProspectiveTest(unittest.TestCase):
    def test_exact_direction(self):
        for cells in ((0,0,0,0),(0,1,1,2),(1,0,0,9),(3,2,2,4),(2,0,0,2)):
            hit,miss,false,correct=cells
            # Uniformly pick the successes out of a fixed entrant list.
            counts=[sum(i<hit+false for i in picked)
                    for picked in combinations(range(sum(cells)),hit+miss)]
            self.assertAlmostEqual(valid.fisher(*cells),sum(i>=hit for i in counts)/len(counts))
        self.assertEqual(valid.fisher(1,0,0,9),0.1)
        with self.assertRaises(ValueError):
            valid.fisher(-1,0,0,0)

    def test_ignore_absent_populations(self):
        records=[dict(alive57600=a,alive72000=b,test=c)
                 for a,b,c in ((0,0,0),(1,1,0),(1,0,10),(1,1,15))]
        x=valid.table(records,"test")
        self.assertEqual((x["entrants"],x["hit"],x["miss"],x["false"],x["correct"]),(3,1,1,1,0))

    def test_labels_include_a_second_route(self):
        g=dict.fromkeys(t.layout(3),0)
        # A, A-B, B-C with opposite motor sign. The isolated path rule rejects it.
        g.update({("input",0):1,("input",1):1,("edge",1,0):-1,
                  ("edge",2,1):1,("motor",2,5):1})
        self.assertEqual(cohort.compare(g,(0,1,2)),0)
        self.assertEqual(motors.labels(g),{0,3})
        self.assertEqual(t.reconstruct(g,3,[47,48,42])[2],6)

    def test_increments(self):
        g=dict.fromkeys(t.layout(4),0)
        # A, A-B, A−2B+C and C−A.
        g.update({("input",0):1,("input",1):1,("edge",1,0):-1,
                  ("input",2):1,("edge",2,0):-1,("edge",2,1):-1,("motor",2,0):1,
                  ("input",3):-1,("edge",3,0):1,("edge",3,1):-1,("motor",3,0):1})
        self.assertEqual(motors.labels(g),{1,2,3})
        self.assertEqual(t.reconstruct(g,4,[42,50,53,60])[2:],(-5,11))

    def test_impulse_expansion(self):
        import random
        rng=random.Random(24399)
        for size in range(7):
            for _ in range(120):
                g={k:rng.randint(-2,2) for k in t.layout(size)}
                self.assertEqual(forecast.recursive(g,size),motors.labels(g)-{3})
        self.assertEqual(forecast.prediction(None,dict(active=0))["pattern_flag"],0)

    def test_forecast_does_not_count_absences_as_entrants(self):
        data=[dict(alive57600=a,alive72000=b,x=c) for a,b,c in
              ((0,0,None),(512,0,3),(512,10,3),(512,0,1),(512,40,4))]
        z=forecast.rankings(data,"x")
        self.assertEqual((z["wins"],z["losses"],z["ties"],z["accuracy"]),(3,0,1,7/8))
        self.assertEqual(len(forecast.SEEDS),512)
        self.assertTrue(set(forecast.SEEDS).isdisjoint(valid.SEEDS+cohort.follow.SEEDS))

    def test_distinct_origins_and_fields(self):
        self.assertEqual(len(valid.SEEDS),len(set(valid.SEEDS)))
        self.assertEqual(len(valid.CONTROL),8)
        self.assertTrue(set(valid.SEEDS).isdisjoint(cohort.follow.SEEDS))
        keys=valid.SEEDS+allocate.FIELDS+motors.KEYS+behavior.FIELDS
        self.assertLess(max(keys),2**32)
        self.assertEqual(len(set(keys)),len(keys))


if __name__=="__main__":
    unittest.main()
