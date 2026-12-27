"""Small positive and negative checks for frozen inheritance and paired accounting."""
import unittest

from examples.research.duet.experience.opening import follow, test_opening
from examples.research.duet.experience.opening.gradual.audit import encode
from examples.research.duet.experience.origin_link.no_new import frames, measure, origins, run, verify


def extinct():
    ordinary = test_opening.extinct(follow,run.ARM)
    base = dict(zip(follow.SPEC,ordinary))
    rows = []
    for phase,i in run.SPEC:
        v = base[phase if phase in ("source","hard") else "third",i].copy()
        v[follow.HEADER.index("phase")] = phase
        rows.append([v[0],*(["0"]*len(run.EXTRA)),*v[1:]])
    return rows,ordinary


class NoNewTest(unittest.TestCase):
    def test_assignment(self):
        self.assertEqual(len(set(run.SEEDS)),1024)
        self.assertEqual(run.CONTROL,run.SEEDS[::64])
        self.assertEqual(len(run.CONTROL),16)
        self.assertFalse(set(run.SEEDS)&origins.recent())

    def test_no_resurrection_and_control(self):
        rows,original = extinct()
        raw = encode(run.HEADER,[rows[0]])
        baseline = encode(follow.HEADER,original)
        states = encode(frames.HEADER,[])
        args = dict(states=states,seeds=[1],checks=[1])
        out = verify.analysis(raw,baseline,**args)
        self.assertEqual(measure.restore(iter([rows[0]])),rows)
        self.assertEqual(out["states.csv"],states)
        self.assertIn(b'"joint_pass": false',out["records.json"])
        for row in original:
            row[0] = "0"*64
        with self.assertRaises(ValueError):
            verify.analysis(raw,encode(follow.HEADER,original),**args)
        with self.assertRaises(ValueError):
            verify.analysis(encode(run.HEADER,rows),baseline,**args)

    def test_changed_frozen_counters(self):
        rows,_ = extinct()
        for phase in run.FROZEN:
            for column in (*run.MUTATION,"checked_copies","eligible_age","unequal_readings","altered"):
                trial = [r[:] for r in rows]
                trial[run.SPEC.index((phase,1))][run.HEADER.index(column)] = "1"
                with self.subTest(phase=phase,column=column),self.assertRaises(ValueError):
                    measure.validate(1,trial)

    def test_intervention_before_divergence(self):
        rows,_ = extinct()
        t = measure.validate(1,rows)
        t["fourth",2]["active"] = 1
        t["fourth",3]["altered"] = 1
        with self.assertRaises(ValueError):
            measure.branch(1,t,"fourth")
        t["fourth",1]["altered"] = 1
        self.assertEqual(measure.branch(1,t,"fourth")["first_different"],2)

    def test_sign_threshold_and_reverse(self):
        rows = [dict(frozen=1,fourth=1,third=0) for _ in range(6)]
        self.assertEqual(measure.test(rows,"frozen","third")["adjusted"],0.0625)
        rows.extend([dict(frozen=2,fourth=1,third=0),dict(frozen=1,fourth=5,third=1),
                     dict(frozen=0,fourth=0,third=0)])
        q = measure.test(rows,"fourth","third")
        self.assertEqual((q["adjusted"],q["passed"],q["wins"],q["both"],q["neither"]),
                         (0.03125,1,7,1,1))
        rows = [dict(frozen=0,third=1) for _ in range(7)]
        self.assertFalse(measure.test(rows,"frozen","third")["passed"])
        with self.assertRaises(ValueError):
            measure.test(rows,"hard","frozen")

    def test_frame_membership(self):
        b = [dict(phase=p,seed=1,end=2,births=1,native_mutations=0,altered=0)
             for p in run.PHASES]
        rows = [[1,p,2,1 if p=="source" else 2,0,1,0,270000,"f"*64] for p in run.PHASES]
        self.assertEqual(len(frames.check(encode(frames.HEADER,rows),b)),5)
        rows[1][6] = 1
        with self.assertRaises(ValueError):
            frames.check(encode(frames.HEADER,rows),b)
        rows[1][6] = 0
        rows[2][-1] = "0"*64
        with self.assertRaises(ValueError):
            frames.check(encode(frames.HEADER,rows),b)


if __name__=="__main__":
    unittest.main()
