"""Check cost accounting and pair selection on synthetic histories."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.headroom import run, test_headroom, toll


class ChargeTest(unittest.TestCase):
    def setUp(self):
        self.seed = run.SEEDS[0]
        rows = test_headroom.extinct("move")
        self.base = run.validate((self.seed,"move"),rows)
        parts = {(r[2],int(r[3])):r for r in rows}
        self.rows = []
        for phase,i in toll.SPEC:
            raw = parts["hard" if phase=="paid" else phase,i]
            self.rows.append([raw[0],raw[1],phase,raw[3],*(["0"]*len(toll.COST)),*raw[4:]])

    def test_schedule(self):
        t = toll.validate(self.seed,self.rows,self.base)
        self.assertEqual(len(t),36)
        summary = toll.origin(self.seed,t)
        self.assertEqual(summary["paid"],0)
        self.assertEqual(summary["target"],0)
        for k in toll.COST:
            bad = deepcopy(self.rows)
            bad[24][toll.HEADER.index(k)] = "1"
            with self.assertRaisesRegex(ValueError,"personal cost accounting"):
                toll.validate(self.seed,bad,self.base)

    def test_changed_control(self):
        self.base["source",1]["decisions"] = 255
        with self.assertRaisesRegex(ValueError,"free replay mismatch"):
            toll.validate(self.seed,self.rows,self.base)

    def test_weighting(self):
        t = toll.validate(self.seed,self.rows,self.base)
        t["paid",1].update(decisions=100,actual=10,ticks=4)
        one = toll.origin(self.seed,t)
        t["paid",1].update(decisions=900,actual=9,ticks=16)
        two = toll.origin(self.seed+1,t)
        paid = next(toll.summary([one,two]))
        self.assertEqual(paid["mean_fee"],Fraction(11,200))
        self.assertEqual(paid["pooled_fee"],Fraction(19,1000))
        self.assertEqual(paid["median_loss"],10)

    def test_effect(self):
        rows = [dict(paid=int(i<10),target=int(i==11)) for i in range(48)]
        effect = toll.effect(rows)
        self.assertEqual(effect["wins"],10)
        self.assertEqual(effect["losses"],1)
        self.assertEqual(effect["ties"],37)
        self.assertEqual(effect["p"],Fraction(24,2048))
        self.assertNotIn("adjusted",effect)


if __name__=="__main__":
    unittest.main()
