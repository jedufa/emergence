"""Accounting and endpoint failures on synthetic cases and paired contrasts."""
from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]))
from examples.research.duet.experience.headroom.from_birth import run, analyze, trajectory


def extinct(arm,lag=7):
    rows = []
    for phase,part in run.schedule(arm):
        row = dict.fromkeys(run.HEADER, 0)
        row.update(seed=run.SEEDS[0],lag=lag,arm=arm,phase=phase,part=part,start=int(bool(rows)))
        if not rows:
            row.update(ticks=1,decisions=256,assessed=0 if arm=="late" else 256)
        rows.append(list(map(str,row.values())))
    return rows


class PaidTest(unittest.TestCase):
    def test_padding_and_identity(self):
        for lag in (5,7):
            for arm in run.ARMS:
                rows = extinct(arm,lag)
                key = (run.SEEDS[0],arm)
                data = analyze.validate(lag,key,rows)
                self.assertEqual(len(data),40 if arm=="move" else 28)
                for bad in (rows[:-1], [rows[1],*rows[1:]], rows+[rows[-1]]):
                    with self.assertRaises(ValueError):
                        analyze.validate(lag,key,bad)
                with self.assertRaises(ValueError):
                    analyze.validate(12-lag,key,rows)
                rows[-1][run.HEADER.index("births")] = "1"
                with self.assertRaises(ValueError):
                    analyze.validate(lag,key,rows)

    def test_actual_debits(self):
        for arm in ("move","six","late"):
            key = (run.SEEDS[0],arm)
            for k in ("actual","billed","assessed"):
                bad = extinct(arm)
                bad[0][run.HEADER.index(k)] = "1"
                with self.assertRaisesRegex(ValueError,"personal fee"):
                    analyze.validate(7,key,bad)

    def test_short_cap_can_respond_only_at_five(self):
        rows = extinct("six")
        for field in ("checks","probes","favors","different"):
            rows[0][run.HEADER.index(field)] = "1"
        key = (run.SEEDS[0],"six")
        with self.assertRaisesRegex(ValueError,"decision count"):
            analyze.validate(7,key,rows)
        for row in rows:
            row[0] = "5"
        analyze.validate(5,key,rows)

    def test_signed_contrasts(self):
        values = {(s,a,p):dict(alive=0,response=Fraction(0)) for s,a in run.CASES
                  for p,i in run.schedule(a)}
        for s in run.SEEDS[:9]:
            values[s,"move","hard"]["alive"] = 1
            values[s,"move","source"]["response"] = Fraction(-1,4)
        panel = list(analyze.contrasts(values,run.SEEDS))
        self.assertEqual(len(panel),8)
        self.assertEqual(panel[0]["adjusted"],Fraction(16,512))
        self.assertTrue(panel[0]["passed"])
        self.assertEqual(panel[3]["losses"],9)
        self.assertFalse(panel[3]["passed"])
        self.assertEqual(panel[4]["wins"],9)
        self.assertEqual(panel[5]["ties"],24)
        self.assertEqual(panel[7]["losses"],9)
        self.assertFalse(panel[7]["passed"])

    def test_capture_loss_return(self):
        key = (run.SEEDS[0],"move")
        t = analyze.validate(7,key,extinct("move"))
        # Illustrative census values only, for the descriptive reduction.
        for i in [1,3]:
            t["source",i].update(active=8,deep=4,wide=6,power=56,
                                 silent_power=16,probes=10,favors=4,avoids=2)
        records = list(trajectory.timeline({key[0]:t},[key[0]],key[1]))
        self.assertEqual([r["lost"] for r in records[:3]],[0,1,0])
        self.assertEqual([r["half"] for r in records[:3]],[1,0,1])
        self.assertEqual(records[0]["response"],Fraction(1,5))
        self.assertEqual(records[0]["silent"],1)
        self.assertEqual(records[0]["depth"],Fraction(1,2))
        self.assertEqual(records[1]["depth"],0)

    def test_incomplete_primary_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            with self.assertRaisesRegex(ValueError,"incomplete primary"):
                analyze.analyze(7,Path(work),check=True,seeds=run.SEEDS[:-1])


if __name__=="__main__":
    unittest.main()
