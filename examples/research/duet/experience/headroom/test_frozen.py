"""Check removal of all new mutations without changing the paired source."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.headroom import frozen, run, test_headroom


class WithdrawalTest(unittest.TestCase):
    def setUp(self):
        self.seed = run.SEEDS[0]
        rows = test_headroom.extinct("move")
        self.base = run.validate((self.seed,"move"),rows)
        parts = {(r[2],int(r[3])):r for r in rows}
        self.rows = []
        for phase,i in frozen.SPEC:
            raw = parts["hard" if phase=="fixed" else phase,i]
            self.rows.append([raw[0],raw[1],phase,raw[3],"0","0",*raw[4:]])

    def test_schedule(self):
        t = frozen.validate(self.seed,self.rows,self.base)
        self.assertEqual(len(t),36)
        summary = frozen.origin(self.seed,t)
        self.assertEqual(summary["fixed"],0)
        self.assertEqual(summary["target"],0)
        for k in ("native_changes","checked_copies"):
            bad = deepcopy(self.rows)
            bad[24][frozen.HEADER.index(k)] = "1"
            with self.assertRaisesRegex(ValueError,"mutation during withdrawal"):
                frozen.validate(self.seed,bad,self.base)

    def test_changed_control(self):
        self.base["source",1]["decisions"] = 255
        with self.assertRaisesRegex(ValueError,"mutation-on replay mismatch"):
            frozen.validate(self.seed,self.rows,self.base)

    def test_pairing(self):
        rows = [dict(fixed=int(i<10),target=int(i==11)) for i in range(48)]
        effect = frozen.effect(rows)
        self.assertEqual(effect["wins"],10)
        self.assertEqual(effect["losses"],1)
        self.assertEqual(effect["ties"],37)
        self.assertEqual(effect["p"],Fraction(24,2048))
        self.assertNotIn("adjusted",effect)


if __name__=="__main__":
    unittest.main()
