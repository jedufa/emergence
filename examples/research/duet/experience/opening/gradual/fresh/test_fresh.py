"""Small synthetic checks including the fourth-reading control and panel ordering."""
import csv
import io
import unittest

from examples.research.duet.experience.opening import test_opening
from examples.research.duet.experience.opening.gradual import audit, panel
from examples.research.duet.experience.opening.gradual.fresh import run, verify


def dead(name):
    rows = test_opening.extinct(verify,name)
    pos = verify.HEADER.index("phase")
    fourth = [r[:pos]+["fourth"]+r[pos+1:] for r in rows[-8:-4]]
    return rows[:-4]+fourth+rows[-4:]


class FreshTest(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(run.SEEDS)),256)
        self.assertFalse(set(run.SEEDS)&set(panel.SEEDS+panel.REPEAT))
        self.assertEqual(len(set(run.KEYS)),512)
        self.assertEqual(len(run.SPEC),40)
        self.assertEqual(run.PHASES,("short","third","fourth","hard"))

    def test_retains_zeroes(self):
        rows = [dead(name) for name in run.ARMS]
        live = audit.encode(run.HEADER,[block[0] for block in rows])
        raw, out = verify.analyze(live,seeds=[1],checks={1})
        expected = audit.encode(run.HEADER,sum(rows,[]))
        self.assertEqual(raw["panel.csv"],expected)
        self.assertEqual(raw["alt.csv"],expected)
        tests = list(csv.DictReader(io.StringIO(out["paired.csv"].decode())))
        self.assertEqual(len(tests),9)
        self.assertTrue(all(int(r["ties"])==1 and float(r["adjusted"])==1 for r in tests))

    def test_wrong_fourth_label_and_fee(self):
        for i,k,value in [(32,"phase","blind"), (32,"phase","third"),
                          (0,"K","4"), (0,"paid","1"), (1,"active","1")]:
            raw = dead("PL")
            raw[i][run.HEADER.index(k)] = value
            with self.subTest(i=i,k=k),self.assertRaises(ValueError):
                verify.validate(1,"PL",raw)

    def test_fourth_divergence(self):
        t = verify.validate(1,"SL",dead("SL"))
        t["fourth",2]["active"] = 1
        with self.assertRaises(ValueError):
            verify.branch(1,"SL",t,"fourth")
        t["fourth",1]["altered"] = 2
        fourth = verify.branch(1,"SL",t,"fourth")
        self.assertEqual((fourth["changed_scores"],fourth["first_different_window"]),(2,2))
        self.assertEqual(verify.branch(1,"SL",t,"third")["changed_scores"],0)


if __name__=="__main__":
    unittest.main()
