"""Small positive and negative checks of the independent forecast reconstruction."""
import csv
import io
import unittest

from examples.research.duet.experience.opening import follow, test_opening
from examples.research.duet.experience.opening.gradual import audit
from examples.research.duet.experience.origin_link import forecast, validation
from examples.research.duet.experience.origin_link.independent import census, run, verify


class IndependentTest(unittest.TestCase):
    def test_assignment(self):
        before = forecast.SEEDS, forecast.CONTROL
        with run.assigned():
            self.assertEqual(len(set(forecast.SEEDS)),1024)
            self.assertEqual(forecast.CONTROL,forecast.SEEDS[::64])
            self.assertEqual(len(forecast.CONTROL),16)
            self.assertFalse(set(forecast.SEEDS)&set(before[0]+validation.SEEDS+follow.SEEDS))
        self.assertEqual((forecast.SEEDS,forecast.CONTROL),before)

    def test_no_resurrection(self):
        rows = test_opening.extinct(follow,"S2400")
        live = audit.encode(follow.HEADER,[rows[0]])
        raw,out = verify.analysis(live,audit.encode(census.COLUMNS,[]),audit.encode(census.DIGESTS,[]),
                                  seeds=[1],controls=[1])
        self.assertEqual(raw["panel.csv"],audit.encode(follow.HEADER,rows))
        self.assertEqual(raw["control.csv"],raw["panel.csv"])
        for table in ("prediction.csv","tests.csv"):
            tests = list(csv.DictReader(io.StringIO(out[table].decode())))
            self.assertEqual(len(tests),2)
            self.assertTrue(all(float(v["adjusted"])==1 for v in tests))
        with self.assertRaises(ValueError):
            verify.analysis(live,audit.encode(census.COLUMNS,[]),
                            audit.encode(census.DIGESTS,[[1,"source",1,300000,"b"*64]]),seeds=[1])
        with self.assertRaises(ValueError):
            verify.analysis(audit.encode(follow.HEADER,rows),audit.encode(census.COLUMNS,[]),
                            audit.encode(census.DIGESTS,[]),seeds=[1])

    def test_actual_weight_signs_and_denominator(self):
        g = dict.fromkeys(census.keys(3),0)
        g.update({("input",0):3,("edge",1,0):1,("edge",2,1):4,
                  ("edge",2,0):-2,("motor",2,0):6,("motor",2,5):-6})
        code = census.pack(g,3)
        self.assertEqual(census.unpack(code,3),g)
        graphs = {(3,code):1,(0,"."):2}
        v = census.prediction(dict(active=3,power=3,deep=1),(3,graphs))
        self.assertEqual((v["prior"],v["carriers"],v["pattern_flag"]),(1,1,1))
        graphs[0,"."] += 1
        self.assertEqual(census.prediction(dict(active=4,power=3,deep=1),(4,graphs))["pattern_flag"],0)
        for ref in (dict(active=4,power=3,deep=0),dict(active=3,power=3,deep=1),
                    dict(active=4,power=4,deep=1)):
            with self.assertRaises(ValueError):
                census.prediction(ref,(4,graphs))
        with self.assertRaises(ValueError):
            census.unpack(code[:-1],3)

    def test_rank_ties_and_dead_origin(self):
        rows = [dict(alive57600=True,alive72000=i==0,score=v) for i,v in enumerate([2,2,2,1,3])]
        rows.append(dict(alive57600=False,alive72000=False,score=None))
        self.assertEqual(verify.ranking(rows,"score"),dict(feature="score",pairs=4,
                         wins=1,losses=1,ties=2,accuracy=0.5))
        self.assertIsNone(verify.ranking(rows[1:],"score")["accuracy"])

    def test_adjusted_boundary_and_counts(self):
        rows = [dict(alive72000=1,third=0) for _ in range(7)]
        self.assertEqual(verify.survival(rows,"third")["adjusted"],0.0625)
        rows.extend([dict(alive72000=1,third=0),dict(alive72000=1,third=1),
                     dict(alive72000=0,third=0)])
        q = verify.survival(rows,"third")
        self.assertEqual((q["adjusted"],q["both"],q["neither"]),(0.03125,1,1))
        cases = [dict(alive57600=1,alive72000=i<2,pattern_flag=i<2) for i in range(5)]
        cases.append(dict(alive57600=0,alive72000=0,pattern_flag=1))
        p = verify.prediction(cases,"pattern_flag")
        self.assertEqual((p["entrants"],p["hit"],p["correct"],p["adjusted"]),(5,2,3,0.4))


if __name__=="__main__":
    unittest.main()
