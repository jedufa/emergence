"""Small controls for the two forecast-error interventions."""
from itertools import product
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.filters import exchange as x
from examples.research.duet.experience.origin_link import trace as t


class ExchangeTest(unittest.TestCase):
    def test_signed_contrasts(self):
        for mode,sign in product((1,4),(-1,1)):
            g=dict.fromkeys(t.layout(3),0)
            g["input",0]=g["edge",1,0]=1
            g["edge",2,1]=sign
            g["motor",2,0]=sign
            g[("input",2) if mode==4 else ("edge",2,0)]=-sign
            classes=x.motors.labels(g)
            self.assertEqual(classes-{3},{2 if mode==4 else 0})
            for a,b,c in product((1,27,1023),repeat=3):
                actual=t.reconstruct(g,3,[a,b,c])
                readings=[b,b,c] if mode==4 else [a,a,c]
                changed=t.reconstruct(g,3,readings)
                self.assertEqual(sign*actual[2],c-(a if mode==4 else b))
                self.assertEqual(sign*changed[2],c-(b if mode==4 else a))

    def test_disposable_build(self):
        for alt,make in ((False,x.customize),(True,x.independent)):
            with tempfile.TemporaryDirectory() as work:
                tmp=Path(work)
                for name in ("opening/long.cpp","growth/field.hpp","origin_link/motors.cpp"):
                    target=tmp/name
                    target.parent.mkdir()
                    shutil.copyfile(x.run.HERE.parent/name,target)
                make(None,None,tmp/"opening",alt)
                code=(tmp/"origin_link/motors.cpp").read_text()
                self.assertIn("for (int mask:{0,4,1})",code)
                for key in x.fields.FIELDS:
                    self.assertIn(f"{key}u",code)
                self.assertIn("h.age<3",code)
                if alt:
                    self.assertNotIn("h.replay(",code)
                    self.assertIn("selected==1 && lag==2",code)
                    self.assertIn("selected==4 && lag==1",code)
                else:
                    self.assertIn("selected==4) h.replay(net,limit,other,128,1,h.back(2))",code)
                    self.assertIn("h.replay(net,limit,other,128,2,h.back(1))",code)

    def test_exposures_and_identical_controls(self):
        table={(p,i):dict(ticks=3600,decisions=10000,altered=0,active=42,births=1,
                          start=57600+3600*(i-1),checks=1 if p=="hard" else 0)
               for p in ("hard","third") for i in range(1,5)}
        self.assertEqual(x.checks(4,table,[1]*4)["first_different"],0)
        with self.assertRaises(ValueError):
            x.checks(0,table,[1]*4)
        table["third",1]["births"]=2
        with self.assertRaisesRegex(ValueError,"divergence"):
            x.checks(1,table,[1]*4)
        table["third",1]["altered"]=2
        with self.assertRaisesRegex(ValueError,"exposure"):
            x.checks(1,table,[1]*4)
        result=x.checks(1,table,[2,1,1,1])
        self.assertEqual((result["changed"],result["first_different"],result["last"]),(2,1,72000))


if __name__=="__main__":
    unittest.main()
