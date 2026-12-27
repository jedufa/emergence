"""Accounting, graph connectivity, ranking and missing-cell regression tests."""
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.upkeep import analyze as a


class Payment(unittest.TestCase):
    def test_paired_exact(self):
        self.assertEqual(a.exact([0]*48)["adjusted"],1)
        self.assertEqual(a.exact([1,-1,0])["p"],1)
        self.assertEqual(a.exact([1]*10+[0]*38)["adjusted"],1/32)
        self.assertIsNone(a.exact([])["mean_difference"])

    def test_rank_pairs(self):
        rows={(i,"own128"):{"present":1,"alive":int(i<2),**dict.fromkeys(a.RANK,v)}
              for i,v in enumerate([8,6,6,5])}
        rows[7,"own128"]={"present":0,"alive":0}
        for r in a.rank(rows,"own128"):
            self.assertEqual(r["probability"],Fraction(7,8))
            self.assertEqual((r["tied"],r["correct"]),(1,3))
        self.assertTrue(all(r["probability"] is None for r in a.rank(rows,"free")))

    def test_missing_and_invalid_records(self):
        with self.assertRaisesRegex(ValueError,"short episode"):
            a.validate(1,"free",[])
        row=["1","free","source","1"]+["0"]*(len(a.HEADER)-4)
        spec=[("source",1)]
        def set_value(name,n):
            row[a.HEADER.index(name)]=str(n)
        set_value("ticks",1)
        set_value("decisions",256)
        a.validate(1,"free",[row],spec=spec)
        set_value("paid",1)
        with self.assertRaisesRegex(ValueError,"fee"):
            a.validate(1,"free",[row],spec=spec)
        set_value("paid",0)
        set_value("credit",10)
        with self.assertRaisesRegex(ValueError,"decision audit"):
            a.validate(1,"free",[row],spec=spec)
        set_value("credit",0)
        set_value("related",1)
        with self.assertRaisesRegex(ValueError,"kinship"):
            a.validate(1,"free",[row],spec=spec)

    def test_cpp(self):
        with tempfile.TemporaryDirectory() as work:
            for src in (HERE/"check.cpp",HERE.parent/"dormant/check.cpp"):
                with self.subTest(path=src.name,study=src.parent.name):
                    exe=Path(work)/"test"
                    subprocess.run(["g++","-std=c++20","-O2","-fno-strict-aliasing",
                                    "-DDUET_UNITS=2",src,"-o",exe],check=True)
                    subprocess.run([exe],check=True)


if __name__=="__main__":
    unittest.main()
