"""A hand-built policy mosaic that changes the native winning action."""
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.assembly import linkage as study, active


def probe():
    # One intact strand rewards gathering via feature 0. The other
    # rewards it via health. The received blocks carry neither reward.
    empty = [0]*112
    bias,health = empty.copy(),empty.copy()
    bias[5]=2
    health[19]=2
    v = dict.fromkeys(study.EVENT,0)
    v["child"]=605
    for side,uid,born,site in (("lead",550,2408,31),("other",560,2420,0)):
        v.update({side+"_"+key:value for key,value in dict(id=uid,born=born,site=site,energy=60,
                  health=100,age=2449-born,source_a=300,source_b=320,east=int(side=="lead")).items()})
        for key in study.CHOICES:
            v[side+"_"+key]=5
        v[side+"_copies"]="w"+"".join(str(x+2) for x in empty*2+(bias+health)*2)
    return v


class LinkageChecks(unittest.TestCase):
    def test_disjoint_seeds(self):
        self.assertEqual(len(set(study.SEEDS)),256)
        self.assertTrue(set(study.SEEDS).isdisjoint(study.r.SEEDS+study.r.screen.SEEDS))
        self.assertEqual(len(study.PAIRS)*len(study.a.OUTCOMES),12)

    def test_timing_contrast_does_not_count_twice(self):
        seeds=list(range(24))
        cases={(s,arm):dict(alive4800=int(arm=="before"),closed_two=int(arm in ("before","mix")))
               for s in seeds for arm in study.ARMS}
        results=list(study.timing(cases,seeds))
        self.assertEqual(len(results),6)
        self.assertEqual([x["mean_difference"] for x in results],[1,0,1,0.5,-0.5,1])
        self.assertEqual([x["passed"] for x in results],[1,0,1,1,0,1])
        self.assertEqual(results[0]["adjusted"],12/2**24)
        self.assertEqual(results[3]["plus_half"],24)
        self.assertEqual(results[5]["wins"],24)

    def test_inactive_changes_allowed_only_in_state_and_prefix(self):
        row=["0"]*len(study.HEADER)
        inactive=row.copy()
        for key in ("rule","state","prefix"):
            inactive[study.HEADER.index(key)]="changed"
        active.same_observations(row,inactive)
        for key in ("novel","lead_copies","other_matches","births","max_birth"):
            with self.subTest(key=key):
                damaged=inactive.copy()
                damaged[study.HEADER.index(key)]="changed"
                with self.assertRaisesRegex(ValueError,"inactive trait"):
                    active.same_observations(row,damaged)
        with self.assertRaisesRegex(ValueError,"inactive trait"):
            active.same_observations(row,inactive[:-1])

    def test_active_comparisons_reuse_the_right_controls(self):
        self.assertEqual(active.BASE,{"loose":"bodies","both":"mix"})
        self.assertEqual(active.PAIRS,(("loose","bodies"),("both","mix"),("both","loose")))
        self.assertEqual(active.INERT,(("bodies","split"),("mix","weights")))

    def test_signed_midpoint_truncates(self):
        first,second=[0]*112,[0]*112
        first[:3]=[-1,-2,2]
        second[:3]=[0,-1,1]
        self.assertEqual(study.score([first,second],[32]+[0]*15),[0,-32,32,0,0,0,0])

    def test_recombined_rest_and_torus_neighbors(self):
        v=probe()
        choices=study.rescore(v,2450,"lead")
        self.assertEqual([x[5] for x in choices.values()],[0,64,41,41,18])
        event={key:v[key] for key in study.EVENT}
        self.assertEqual(study.check_choices("mix",500,2450,605,event),(2,2))
        with self.assertRaisesRegex(ValueError,"counterfactual"):
            study.check_choices("split",500,2450,605,event)
        event["other_site"]=32
        with self.assertRaisesRegex(ValueError,"adjacent"):
            study.check_choices("mix",500,2450,605,event)

    def test_sensor_copy_and_action_tampering(self):
        for key,value in (("lead_age",0),("lead_matches",1),("lead_00",0)):
            v=probe()
            v[key]=value
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    study.rescore(v,2450,"lead")
        for pos,msg in ((0,"policy block"),(98,"clock allele")):
            v=probe()
            s=v["lead_copies"]
            v["lead_copies"]=s[:pos+1]+"3"+s[pos+2:]
            with self.assertRaisesRegex(ValueError,msg):
                study.rescore(v,2450,"lead")

    def test_no_rest_requires_all_four_and_no_matching_copy(self):
        v=probe()
        v["lead_copies"]="w"+"2"*672
        v["lead_matches"]=15
        for label in study.CHOICES:
            v["lead_"+label]=0
        event={key:v[key] for key in study.EVENT}
        self.assertEqual(study.check_choices("weights",500,2450,605,event),(1,1))
        self.assertEqual(study.rescore(v,2450,"lead")["00"],[0]*7)

    def test_missing_event_is_retained_and_checked(self):
        v=dict.fromkeys(study.EVENT,0)
        self.assertEqual(study.check_choices("whole",256,0,256,v),(0,0))
        v["other_born"]=2401
        with self.assertRaisesRegex(ValueError,"orphaned"):
            study.check_choices("whole",256,0,256,v)


if __name__=="__main__":
    unittest.main()
