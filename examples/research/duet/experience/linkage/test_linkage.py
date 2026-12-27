"""Small ledger and statistic checks. Simulation and frame checks are separate."""
import unittest

from examples.research.duet.experience.linkage import measure, run, verify


def window(**kwargs):
    v=dict.fromkeys(run.HEADER[3:],0)
    v.update(part=1,ticks=50,decisions=200,births=2,checked_copies=4,
             eligible=3,joint=1,switched=2,changed=1,loci=2,copies=1,
             mosaics=1,expressed=1,checks=6,audited_children=4,scores=3,choices=2,food=2)
    v.update(kwargs)
    return v


class Linkage(unittest.TestCase):
    def test_schedule(self):
        source=run.sources()
        self.assertEqual(len(source),243)
        self.assertEqual([run.fields(run.ref.SEEDS[k])[0] for k in (0,1)],
                         [3941000063,3941007579])
        self.assertEqual(run.fields(run.ref.SEEDS[-1])[-1],3948694568)
        self.assertEqual(len(set(run.schedule(run.ref.SEEDS[0]))),21)
        self.assertEqual([a for _,a in run.schedule(run.ref.SEEDS[0])].count("silent"),1)

    def test_reject_invalid_dose(self):
        measure.window(window(),512,"rows")
        for k,bad in (("loci",0),("loci",21),("copies",2),("eligible",1),("mosaics",2),
                      ("joint",2),("changed",3),("expressed",2),("food",3),("scores",1),
                      ("checked_copies",5),("audited_children",7),("ticks",3601),("active",4)):
            with self.subTest(k=k,bad=bad),self.assertRaises(ValueError):
                measure.window(window(**{k:bad}),512,"rows")
        for arm in ("silent","whole"):
            with self.assertRaises(ValueError):
                measure.window(window(),512,arm)
        with self.assertRaises(ValueError):
            measure.window(window(),0,"rows")

    def test_no_edits(self):
        for k in ("additions","deletions","up_attempts","down_attempts","point_changes","altered"):
            with self.subTest(k=k),self.assertRaises(ValueError):
                measure.window(window(**{k:1}),512,"rare")

    def test_control_history(self):
        self.assertTrue(measure.same_outcome([window()],[window(switched=0)]))
        self.assertFalse(measure.same_outcome([window()],[window(ticks=51)]))
        self.assertFalse(measure.same_outcome([window()],[window(),window()]))

    def test_origin_as_unit(self):
        lost=measure.origin(run.ref.SEEDS[1],{})
        self.assertEqual(lost["whole_survival"],0)
        source=run.ref.SEEDS[0]
        fake={(f,a):dict(survival=int(a=="rows"),ticks=100,births=12)
              for f,a in run.schedule(source)}
        wins=measure.origin(source,fake)
        self.assertEqual(wins["rows_survival"],4)
        self.assertEqual(wins["rows_original"],1)
        self.assertEqual(wins["whole_births"],48)
        test=measure.compare([wins,lost],"whole","rows","survival")
        self.assertEqual((test["wins"],test["losses"],test["ties"],test["net"]),(0,1,1,-4))
        self.assertEqual(test["adjusted"],1.0)

    def test_adjustment(self):
        data=[dict(whole_ticks=12,rows_ticks=1)]*8
        self.assertEqual(measure.compare(data[:7],"whole","rows","ticks")["passed"],0)
        self.assertEqual(measure.compare(data,"whole","rows","ticks")["adjusted"],6/128)
        self.assertEqual(measure.compare(data,"whole","rows","ticks")["passed"],1)
        with self.assertRaises(ValueError):
            measure.compare(data,"rare","rows","ticks")

    def test_splitting(self):
        rows=[dict(a=i,b="values") for i in range(10)]
        blocks=dict(verify.split("a",rows,35))
        self.assertGreater(len(blocks),1)
        self.assertEqual([int(v["a"]) for data in blocks.values() for v in verify.read_rows(data,["a","b"])],
                         list(range(10)))
        with self.assertRaises(ValueError):
            verify.read_rows(b"a,b\n1,2,3\n",["a","b"])


if __name__=="__main__":
    unittest.main()
