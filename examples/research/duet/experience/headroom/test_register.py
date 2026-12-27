"""Check the supplied-history audit on synthetic windows."""
from copy import deepcopy
import csv
from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.headroom import register as r, run


def extinct(s,arm):
    rows = []
    for phase,part in r.schedule(arm):
        row = dict.fromkeys(r.HEADER, 0)
        row.update(seed=s,arm=arm,phase=phase,part=part,start=int(bool(rows)))
        if not rows:
            row.update(ticks=1,decisions=256)
        rows.append(list(map(str,row.values())))
    ages = [[str(s),arm,str(i+1),"0","0","0","0"] for i in range(12)]
    return rows,ages


class RegisterTest(unittest.TestCase):
    def test_denominators(self):
        for arm in r.ARMS:
            key = r.SEEDS[0],arm
            rows,ages = extinct(*key)
            t,_ = r.validate(key,rows,ages)
            self.assertEqual(len(t),48 if arm=="register" else 28)
            self.assertEqual(r.source(t)["payoff"],0)
            t["source",24].update(credit=3,same_site=2,active=10,wide=4,silent=3)
            t["source",22].update(regret=2,same_site=10)
            t["source",21].update(regret=10,same_site=20)
            t["hard",1].update(regret=50,same_site=60)
            summary = r.source(t)
            self.assertEqual(summary["long"],Fraction(2,5))
            self.assertEqual(summary["silent_long"],Fraction(3,20))
            self.assertEqual(summary["payoff"],Fraction(1,12))

    def test_truncation_and_invalid_counts(self):
        key = r.SEEDS[0],"register"
        rows,ages = extinct(*key)
        for bad,later in [(rows[1:],ages),(rows,ages[:11]),(rows,ages[::-1]),(rows,ages[1:]+ages[:1])]:
            with self.assertRaises(ValueError):
                r.validate(key,bad,later)
        for name in (*r.AUDIT,"links"):
            bad = deepcopy(rows)
            bad[0][r.HEADER.index(name)] = "1"
            with self.assertRaises(ValueError):
                r.validate(key,bad,ages)
        fake = deepcopy(ages)
        fake[6][3:] = ["1","1","1","0"]
        with self.assertRaisesRegex(ValueError,"lag support"):
            r.validate(key,rows,fake)

    def test_muted_depth(self):
        key = r.SEEDS[0],"muted"
        rows,ages = extinct(*key)
        for name in ("checks","probes","favors","different"):
            rows[0][r.HEADER.index(name)] = "1"
        with self.assertRaisesRegex(ValueError, "older signs leaked"):
            r.validate(key,rows,ages)

    def test_pairs_and_tests(self):
        self.assertEqual(len(set(r.CASES)),72)
        values = {(s,k):dict(hard=0,repeat=0,zero=0,target=0,recent=0,older=0,long=0,
                              silent_long=0,response=0,payoff=0,nothing=0)
                  for s in r.SEEDS for k in (*r.ARMS,"blank","move")}
        for seed in r.SEEDS[:12]:
            values[seed,"register"].update(hard=1,recent=1,older=1, long=Fraction(1,5),payoff=-1)
        table = list(r.contrasts(values))
        self.assertEqual(len(table),13)
        self.assertEqual(table[0]["adjusted"],Fraction(26,4096))
        self.assertEqual(table[8]["wins"],12)
        self.assertEqual(table[9]["mean_difference"],Fraction(1,10))
        self.assertEqual(table[11]["ties"],24)
        self.assertEqual(table[12]["losses"],12)

    def test_empty_full_archive(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder/"register").mkdir()
            with (folder/"panel.csv").open("x",newline="") as src:
                w = csv.writer(src)
                w.writerow(run.HEADER)
                for s,arm in run.CASES:
                    rows,_ = extinct(s,"limited" if arm=="six" else "register")
                    for row in rows:
                        w.writerow([row[0],arm,*row[2:4],*row[4+len(r.AUDIT):]])
            for i,(name,header) in enumerate([("panel",r.HEADER),("ages",r.TRACE)]):
                with (folder/"register"/(name+".csv")).open("x",newline="") as src:
                    w = csv.writer(src)
                    w.writerow(header)
                    for key in r.CASES:
                        w.writerows(extinct(*key)[i])
            out = folder/"register"/"res"
            r.analyze(folder,out)
            r.verify(folder)
            (out/"lags.csv").write_text("replaced data\n")
            with self.assertRaisesRegex(ValueError,"changed register"):
                r.verify(folder)


if __name__=="__main__":
    unittest.main()
