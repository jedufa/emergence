"""Independent checks for the paid signal confirmation, including losses and input corruption."""
from fractions import Fraction
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from examples.research.duet.experience.headroom.from_birth.repeat import panel


class PaidRepeat(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(panel.CASES),256)
        self.assertEqual(len(set(panel.SEEDS)),128)
        self.assertTrue(set(panel.SEEDS).isdisjoint(panel.run.SEEDS))
        self.assertEqual(panel.CONTROLS,[panel.CASES[i+j] for i in range(0,256,64) for j in (0,1)])
        self.assertEqual(sum(len(panel.run.schedule(a)) for _,a in panel.CASES),8704)

    def test_signed_contrasts(self):
        data={}
        for i in range(16):
            for name in ("hard","recent","older","target"):
                data[i,"move",name]={"alive":int(name!="target" and i<8)}
            data[i,"six","hard"]={"alive":int(i>=8)}
        tests=list(panel.contrast(data,range(16)))
        self.assertEqual(len(tests),4)
        self.assertEqual((tests[0]["wins"],tests[0]["losses"],tests[0]["passed"]),(8,8,0))
        for test in tests[1:]:
            self.assertEqual(test["adjusted"],Fraction(1,32))
            self.assertEqual((test["wins"],test["losses"],test["ties"],test["passed"]),(8,0,8,1))
        for i in range(16):
            data[i,"move","target"]["alive"]=1
        for test in list(panel.contrast(data,range(16)))[1:]:
            self.assertEqual((test["wins"],test["losses"],test["passed"]),(0,8,0))

    def test_entry_checks_and_truncation(self):
        top=(",".join(panel.run.HEADER)+"\n").encode()
        with TemporaryDirectory() as work:
            for i,raw in enumerate((b"wrong\n",top,top+b"one\n"*41)):
                folder=Path(work)/str(i)
                folder.mkdir()
                with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                    panel.split(raw,panel.CASES[:1],folder)

    def test_matching_history_required(self):
        data={}
        for i in range(3):
            data[i,"move","source"]=dict(active=512,deep=25,width=8,response=0.1)
            for name in ("hard","recent","older","target"):
                data[i,"move",name]={"alive":int(name!="target")}
            data[i,"six","hard"]={"alive":0}
        data[1,"move","target"]["alive"]=1
        data[2,"move","older"]["alive"]=0
        self.assertEqual([x["specific"] for x in panel.patterns(data,range(3))],[1,0,0])


if __name__=="__main__":
    unittest.main()
