"""Accounting, negative tests and independent comparisons for admission priority."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.gate.test_gate import synthetic
from examples.research.duet.experience.priority import analyze as study, build, run


def rows(mode=1):
    case=(49,40,mode)
    data=[]
    for row in synthetic(run.baseline(*case[:2])):
        b=int(row[run.gate.HEADER.index("births")])
        data.append(list(map(str,(mode,0,0,0,0,9*b,9*b,b)))+row)
    return case,data


class PriorityTest(unittest.TestCase):
    def test_controlled_panel(self):
        for m in (1,2):
            key,data=rows(m)
            r=study.record(key,run.validate(key,data))
            self.assertEqual(r["mean_age"],9)
            self.assertEqual(r["age_shift"],0)

    def test_failures(self):
        for field in run.FIELDS:
            with self.subTest(field=field):
                key,data=rows()
                data[0][run.HEADER.index(field)]="-1"
                with self.assertRaises(ValueError):
                    run.validate(key,data)

    def test_order_and_age(self):
        for index in (0,-1):
            key,data=rows(2)
            v=data[index]
            v[1:5]=["1"]*4
            v[6]=str(int(v[5])-12)
            v[run.HEADER.index("full")]="1"
            for name in ("mutual","sites","winners","edges"):
                i=run.HEADER.index(name)
                v[i]=str(int(v[i])+1)
            i=run.HEADER.index("directed")
            v[i]=str(int(v[i])+2)
            if index==0:
                table=run.validate(key,data)
                self.assertEqual(study.record(key,table)["age_shift"],Fraction(-12,57600))
                v[4]="0"
            with self.assertRaises(ValueError):
                run.validate(key,data)

    def test_material_direction_and_unit(self):
        data={(s,h,m):dict(birth_fraction=Fraction(m,4),response=Fraction(h,100),
                           age_shift=-m,alive=int(m>0 and h==60))
              for s in run.SEEDS for h in (40,60) for m in (0,1,2)}
        effects={x["effect"]:x for x in study.effects(data)}
        self.assertEqual(len(effects),10)
        self.assertEqual(effects["lottery_age_shift"]["losses"],40)
        self.assertEqual(effects["reverse_interaction"]["mean_difference"],1)
        self.assertEqual(effects["lottery_alive"]["mean_difference"],Fraction(1,2))
        self.assertEqual(effects["reverse_response"]["ties"],40)

    def test_shadow_anchor(self):
        cu=build.base.REPO/build.base.NATIVE/"full_evolution_v2.cu"
        blob=build.kernel(build.base.patch(cu.read_text()))
        self.assertIn("ordered_subset(a.born",blob)
        self.assertIn("ration_seats(ids,age,",blob)
        with self.assertRaises(ValueError):
            build.kernel(blob)


if __name__=="__main__":
    unittest.main()
