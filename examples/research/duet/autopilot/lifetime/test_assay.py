import dataclasses
import unittest
from .assay import plan, simulate, measure, feedback_yoke, evaluate, candidate


class Tests(unittest.TestCase):
    def test_schedule(self):
        for seed in range(10):
            for family in (0,1):
                a, b = plan(seed,family), plan(seed,family,True)
                self.assertEqual([(x.phase,x.cue,x.reset) for x in a],
                                 [(x.phase,x.cue,x.reset) for x in b])
                self.assertLessEqual(len(a),256)
                maps = []
                for p in range(3):
                    visits = [x for x in a if x.phase==p and x.cue is not None]
                    self.assertEqual(len(visits),16)
                    self.assertEqual(len({x.cue for x in visits[:4]}),4)
                    self.assertEqual(len({x.cue for x in visits[8:12]}),4)
                    self.assertEqual(sum(x.reset for x in visits),1)
                    ticks = [i for i,x in enumerate(a) if x.phase==p and x.cue is not None]
                    self.assertGreater(ticks[8]-ticks[7]-1,18)
                    maps.append({x.cue:x.target for x in visits})
                self.assertTrue(all(sum(a[k]!=b[k] for k in a)>=2 for a,b in zip(maps,maps[1:])))
    def test_yoke_and_reset(self):
        events = plan(42,0)
        factual = simulate(42,0,"learner","informative")
        fake = feedback_yoke(events,factual,88)
        for p in range(3):
            ticks = [i for i,x in enumerate(events) if x.phase==p and x.cue is not None]
            self.assertEqual(sorted(fake[i] for i in ticks),sorted(factual[i].feedback for i in ticks))
        s = evaluate(1000,0,"learner")
        self.assertEqual(s["informative"],s["sham"])
        self.assertTrue(all(v==8 for v in s["informative"]["late"]))
        self.assertFalse(candidate(evaluate(1000,0,"finite")))
    def test_death_fixed_denominator(self):
        events = plan(42,0)
        trace = simulate(42,0,"learner","informative")
        cutoff = next(i for i,x in enumerate(events) if x.phase==1)
        trace = [x if i<cutoff else dataclasses.replace(x,alive=False,choice=None,feedback=0)
                 for i,x in enumerate(trace)]
        s = measure(events,trace)
        self.assertEqual(s["exposure"],[16,0,0])
        self.assertEqual(s["correct"][1:],[0,0])
        self.assertTrue(s["dead"])
        trace[-1] = dataclasses.replace(trace[-1],alive=True)
        with self.assertRaises(ValueError):
            measure(events,trace)
    def test_bad_trace(self):
        events = plan(42,0)
        trace = simulate(42,0,"learner","informative")
        tick = next(i for i,x in enumerate(events) if x.cue is not None)
        for edit in (dict(uid=2),dict(tick=999),dict(cue=99),dict(births=1),dict(mutations=1),
                     dict(feedback=-trace[tick].feedback),dict(choice=2)):
            altered=trace.copy()
            altered[tick]=dataclasses.replace(trace[tick],**edit)
            with self.assertRaises(ValueError):
                measure(events,altered)
        with self.assertRaises(ValueError):
            measure(events,trace[:-1])
