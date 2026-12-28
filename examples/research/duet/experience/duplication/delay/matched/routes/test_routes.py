"""Small deterministic tests. No compiler, simulation or private snapshots required."""
from pathlib import Path
import csv
import shutil
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[8]))
from examples.research.duet.experience.duplication.delay.matched.routes import audit, forecast


class Controls(unittest.TestCase):
    def test_constant_offset_cancels(self):
        same = (3,)*7
        self.assertEqual(audit.contrast([same],[100]),(0,)*6)
        self.assertEqual(audit.contrast([same],[-100]),(0,)*6)
        self.assertEqual(audit.contrast([(3,1,1,1,1,1,1)],[-10]),(2,)*6)
        # Native output coefficients are strand sums, not their signs.
        g = (0,1,1,2,1,-1,0,0,1,0)
        self.assertEqual(audit.motors([g,g]),((2,4,2,-2,0,0,2),))

    def test_third_not_second_or_latest(self):
        g = (0,1,0,2,0,0,0,0,0,0)
        lag = (0,2)+(0,)*88
        cfg = ([g,()],[lag,(0,)*90])
        flags, normal, flat = audit.evaluate(*cfg,[(1,-1),(5,0),(1,1)],[1],True,True)
        self.assertEqual(flags,(1,1,1,1,0,1,0,0,0))
        self.assertEqual(normal,(-4,0,0,0,0,0))
        self.assertEqual(flat,(0,)*6)
        flags, normal, flat = audit.evaluate(*cfg,[(1,-1),(5,0),(1,1)],[-1],True,False)
        self.assertFalse(any(normal) or any(flat))
        self.assertEqual(flags[3:],(0,)*6)
        for history in ([],[(1,0)]*2,[(1,1)]*3):
            flags, normal, flat = audit.evaluate(*cfg,history,[0],True,True)
            self.assertEqual(flags[1:3],(int(len(history)>=3),0))
            self.assertFalse(any(normal) or any(flat))

    def test_natural_ordered_path(self):
        g = [0]*36
        # Harvest to row 0, row 0 to 1, row 1 to 2, row 2 to action 1.
        for k in (1,19,33,25):
            g[k] = 1
        flags, normal, flat = audit.evaluate([g,()],[(0,)*90]*2,
                                             [(0,-1),(0,0),(0,1)],[-1,0,1],True,True)
        self.assertEqual(flags,(1,)*9)
        self.assertEqual(normal,(-2,0,0,0,0,0))
        self.assertEqual(normal,flat)

    def test_threshold_uses_the_entire_population(self):
        self.assertEqual(forecast.predictions(dict(active=0)),(None,None))
        self.assertEqual(forecast.predictions(dict(active=512,same=25,both=26)),(0,1))
        self.assertEqual(forecast.predictions(dict(active=500,same=25,both=26)),(1,1))

    def test_entry_rule_is_blind_to_all_four_outcomes(self):
        parent = dict(seed=123,active=500,responsive=125,arm="delay")
        entry = dict(group="signal",seed=123,active=500,old_enough=480,unequal=210,responsive=125,
                     flat_responsive=100,usual=60,flat=80,both=35,same=20,agents_sha256="b"*64)
        for bits in range(16):
            p = dict(parent,normal_active=bits&1,novel_active=bits&2,flat_active=bits&4,novelflat_active=bits&8)
            row = forecast.labeled(entry,p)
            self.assertEqual((row["equal_rule"],row["both_rule"]),(0,1))
            self.assertEqual(row["target"],int(bits in (12,13,14,15)))
            self.assertEqual(row["intact"],int(bits in (3,7,11,15)))
        lost = dict(row,active=0,target=0,intact=0,equal_rule=None,both_rule=None)
        before, after = forecast.assess([row]),forecast.assess([row,lost])
        self.assertEqual((after["early_losses"],after["observed"]),(1,1))
        self.assertEqual(before["comparisons"],after["comparisons"])

    def test_insufficient_pass_and_failure(self):
        def row(i,truth,equal,both):
            return dict(seed=i,active=500,same=25*equal,both=25*both,intact=0,
                        target=truth,equal_rule=equal,both_rule=both)
        positive = [row(i,1,1,1) for i in range(4)]
        negative = [row(100+i,0,0,1) for i in range(8)]
        records = positive+negative
        self.assertEqual(forecast.assess(records)["verdict"],"pilot passed")
        self.assertEqual(forecast.assess(records[1:])["verdict"],"insufficient")
        self.assertEqual(forecast.assess(records[:-1])["verdict"],"insufficient")
        self.assertIsNone(forecast.assess(negative)["comparisons"]["equal_rule"]["sensitivity"])
        self.assertIsNone(forecast.assess([])["comparisons"]["both_rule"]["accuracy"])
        result = forecast.assess(records+[row(209,1,0,1),row(210,1,0,1)])
        self.assertEqual(result["verdict"],"pilot missed")
        self.assertEqual([x["seed"] for x in result["comparisons"]["equal_rule"]["misses"]],[209,210])
        tied = positive+[row(100+i,0,0,0) for i in range(8)]
        self.assertEqual(forecast.assess(tied)["verdict"],"pilot missed")

    def test_entry_table_invariants(self):
        summary, rows = audit.verify()
        self.assertEqual(len(rows),31)
        self.assertEqual(sum(r["active"] for r in rows),15871)
        self.assertEqual(sum(r["same"] for r in rows if r["group"]=="lost"),18)
        self.assertEqual(summary["groups"]["focal"]["same"],262)
        parent = audit.run.cases()[0]
        self.assertRaises(ValueError,audit.validate,dict(rows[0],same=1+rows[0]["both"]),parent)
        self.assertRaises(ValueError,audit.validate,dict(rows[0],responsive=0),parent)
        self.assertRaises(ValueError,audit.validate,dict(rows[0],both=-1),parent)
        self.assertRaises(ValueError,audit.validate,dict(rows[0],agents_sha256=forecast.EMPTY),parent)


class Publication(unittest.TestCase):
    def test_every_prediction_and_label(self):
        summary,rows = forecast.verify()
        self.assertEqual(len(rows),128)
        self.assertEqual(summary["observed"]+summary["early_losses"],128)
        live = [r for r in rows if r["active"]]
        for name,k in (("equal_rule","same"),("both_rule","both"),("always_loss",None)):
            result = summary["comparisons"][name]
            counts = dict(tp=0,tn=0,fp=0,fn=0)
            for r in live:
                guess = False if not k else r[k]>=(r["active"]+19)//20
                counts[("tn","fp","fn","tp")[2*r["target"]+int(guess)]] += 1
            self.assertEqual({key:result[key] for key in counts}, counts)

    def test_rejects_changed_forecast(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for p in forecast.DATA.glob("forecast*"):
                shutil.copyfile(p,root/p.name)
            path = root/"forecast.csv"
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            row = next(r for r in rows if int(r["active"]))
            row["equal_rule"] = str(1-int(row["equal_rule"]))
            path.write_bytes(audit.run.table(rows,forecast.HEADER))
            self.assertRaisesRegex(ValueError,"predictions",forecast.verify,root)


if __name__=="__main__":
    unittest.main()
