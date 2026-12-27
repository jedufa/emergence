"""Checks of the frozen classifier, gates, dose matching and origin tests."""
from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.natural_ties import run, forecast as f, verify as v
from examples.research.duet.experience.natural_ties.matched import verify as matched, check_foraging as forage


class TestNatural(unittest.TestCase):
    def test_assignment(self):
        keys=list(f.ROSTER)
        self.assertEqual(len(keys),19)
        self.assertNotIn(run.earlier.old.SEED,keys)
        self.assertEqual(v.CONTROL,[3860283998,3950087342])
        self.assertEqual([x for a in f.ROSTER.values() for x in a],
                         [3905000021+7919*i for i in range(76)])
        self.assertEqual([x for a in matched.run.assign().values() for x in a],
                         [3907000049+7489*i for i in range(57)])
        self.assertEqual(len(set(matched.schedule())),291)

    def test_exact_threshold(self):
        self.assertTrue(f.flag(1000,10,1000,5))
        self.assertFalse(f.flag(999,11,1000,0))
        self.assertFalse(f.flag(1001,10,1000,0))
        self.assertFalse(f.flag(1000,10,1000,6))
        self.assertTrue(f.flag(2000,22,4000,22))
        self.assertFalse(f.flag(2000,22,4000,23))
        self.assertFalse(f.flag(0,0,0,0))

    def test_predictions(self):
        expected=list(f.predict(v.CONTROL[0],[{"flag":1},{"flag":0}]))
        self.assertEqual(len(expected),3)
        self.assertEqual([expected[0][k] for k in run.MODES],[1,0,0,1,1,1,1])

    def test_sign_test_units(self):
        cases=[dict(control=3,D_tie=0)]*8+[dict(control=1,D_tie=1)]*11
        test=v.contrast(cases,"D","control")
        self.assertEqual((test["wins"],test["losses"],test["ties"]),(8,0,11))
        self.assertEqual(test["adjusted"],Fraction(1,32))
        self.assertEqual(test["passed"],1)
        self.assertEqual(v.contrast(cases[8:],"D","control")["p"],1)
        bad=[dict(control=0,D_tie=3)]*8
        self.assertEqual(v.contrast(bad,"D","control")["passed"],0)
        self.assertEqual(matched.sign([3]*8+[0]*11)["adjusted"],Fraction(5,64))
        self.assertEqual(matched.sign([-1]*19)["passed"],0)

    def test_gate_count(self):
        for mode,expected in enumerate([8,3,5,8,3,5],1):
            obs=dict.fromkeys(run.PROBES,0)
            obs.update(tie_possible=3,other_possible=5,decisions=8,
                       eligible_age=expected,exposure=32,sampled=0)
            v.gate(obs,mode)
            obs["eligible_age"]+=1
            with self.assertRaises(ValueError):
                v.gate(obs,mode)

    def test_an_inactive_intervention(self):
        before=dict(ticks="3600",altered="0",active="25",mode="0")
        after=dict(before,mode="1",active="26")
        with self.assertRaises(ValueError):
            v.history_match([before],[after])
        v.history_match([before],[dict(after,altered="3")])

    def test_matching_direction(self):
        x=dict(ticks=12,paired_ticks=12,common=10,applied_ticks=10,applied=20)
        a={(0,5):dict(applied=20)}
        b={(5,0):dict(applied=20)}
        matched.check_pair((x,a),(x,b),False)
        matched.check_pair((x,a),(x,a),True)
        with self.assertRaises(ValueError):
            matched.check_pair((x,a),(x,b),True)
        with self.assertRaises(ValueError):
            matched.check_pair((x,a),(dict(x,applied=21),a),False)

    def test_effect_loss(self):
        x=dict.fromkeys(matched.run.EFFECT,0)
        x.update(candidates=2,applied=1,original=5,losses=1,regret=5,good_site=1,positive=6)
        matched.validate_effect(x)
        with self.assertRaises(ValueError):
            matched.validate_effect(dict(x,revised=1))
        with self.assertRaises(ValueError):
            matched.validate_effect(dict(x,candidates=0))

    def test_interleaved_windows(self):
        def row(label,columns,arm,part):
            return ",".join([label,"1","2",str(arm),str(part)]+["0"]*(len(columns)-4))+"\n"
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            (folder/"prefix.z").write_bytes(zlib.compress(b""))
            with (folder/"windows").open("w") as out:
                out.write((",".join(["0"]*(len(run.HEADER)-1))+"\n")*28)
                for part in range(1,5):
                    for arm in (1,2):
                        out.write(row("window",matched.run.WINDOW,arm,part))
                        out.write(row("type",matched.run.TYPES,arm,part))
            history,blocks,moves=matched.read(folder)
            self.assertEqual(len(history),28)
            for rows in (blocks,moves):
                self.assertEqual([(r["arm"],r["part"]) for r in rows],
                                 [(a,p) for a in (1,2) for p in range(1,5)])

    def test_descriptive_contrasts(self):
        cases=[]
        for seed in f.ROSTER:
            for branch,n in zip(matched.run.ARMS[1:5],(1,4,3,5)):
                cases.append(dict(seed=seed,branch=branch,decisions=n,live=n,births=n,
                                  direct_loss=9-n,survived=int(n>1),applied=3))
        rows,directions=matched.describe(cases,[])
        self.assertEqual((len(rows),len(directions)),(19,0))
        self.assertEqual(rows[0]["count_decisions"],3)
        self.assertEqual(rows[0]["type_direct_loss"],2)
        self.assertEqual(rows[0]["type_minus_count_decisions"],-1)
        self.assertEqual(rows[0]["type_minus_count_direct_loss"],-1)

    def test_signed_harvest(self):
        x=dict.fromkeys(forage.METRICS,0)
        x.update(probes=2,different=2,actions=2,food=2,to_rest=2,
                 good=1,bad=1,actual=2,opposite=10)
        forage.check_counts(x)
        with self.assertRaises(ValueError):
            forage.check_counts(dict(x,opposite=9))
        with self.assertRaises(ValueError):
            forage.check_counts(dict(x,actual=7))
        with self.assertRaises(ValueError):
            forage.check_counts(dict(x,to_rest=1))


if __name__=="__main__":
    unittest.main()
