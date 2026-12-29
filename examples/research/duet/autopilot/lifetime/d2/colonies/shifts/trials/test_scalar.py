"""Small closed-loop audit. The complete comparison is available under scalar.py."""
import json
from pathlib import Path
import tempfile
import unittest

from . import recent_check, short_bound, scalar as s

HERE=Path(__file__).resolve().parent


class ClosedLoop(unittest.TestCase):
    def test_decoy_and_quartets(self):
        for seed in s.SEEDS:
            for schedule in s.SCHEDULES:
                for condition in s.CONDITIONS:
                    paths=s.generate(seed,schedule,condition)
                    self.assertEqual(paths,list(s.tapes.generate(schedule,seed,condition)))
                    # Four true settings in each quartet share the same entire decoy.
                    # Exactly one of the four receives its own sign on every offer.
                    for k in range(0,64,4):
                        self.assertEqual(sum(all(x[1]==x[2] for x in path)
                                             for path in paths[k:k+4]),1)

    def test_thresholds(self):
        baseline=dict(hit1=512,hit2=512,net=0)
        high=dict(hit1=1000,hit2=1000,net=10000)
        fixed,adaptive=s.declarations()
        controls={k:dict(baseline) for k in fixed}
        controls.update({k:dict(high) for k in adaptive})
        g=dict(recent=dict(baseline),false=dict(baseline),clear=high,sham=high)
        full=dict(hit1=615,hit2=615,late1=257,late2=257,net=1)
        for changes in ({},{'hit1':614},{'hit2':614},{'late1':256},{'late2':256},{'net':0}):
            g['full']={**full,**changes}
            gate=s.threshold(g,controls)
            self.assertEqual(gate['passed'],not changes)
            self.assertEqual(gate,s.score.gates(g,controls))
        g['full']=full
        for challenger in [*fixed,'recent','false']:
            row=g[challenger] if challenger in g else controls[challenger]
            row['hit2']+=1
            self.assertFalse(s.score.gates(g,controls)['passed'])
            row['hit2']-=1

    def test_impossible_rise(self):
        # Existence of a favorable meal is hidden when resting. Only the real action
        # can generate a rise in a real life, including a decoy-fed life.
        m=s.reader(0,1)
        trace=bytearray()
        s.measure([[(1,1,1,0,-1),(-1,1,1,0,-1)]],'false',m,trace=trace)
        self.assertEqual(list(trace),[0,0])
        m=s.reader(4095,1)
        trace=bytearray()
        result,_=s.measure([[(1,1,0,0,-1),(-1,0,1,0,-1)]],'false',m,trace=trace)
        self.assertEqual(list(trace),[3,5])
        self.assertEqual(result['net'],-4)
        self.assertEqual(result['losses'],1)

    def test_lethal_decision(self):
        # Rest all the way to a fatal return. Include this decision then stop.
        path=[(1,1,0,0,-1)]*62+[(0,0,0,0,-1),(1,0,1,0,0),(-1,1,1,0,-1)]
        trace=bytearray()
        result,details=s.measure([path],'full',s.reader(0,1),trace=trace)
        self.assertEqual((len(trace),trace[-1],details['terminal_return']),(64,8,1))
        self.assertEqual((result['hit0'],result['net'],result['survived']),(1,-64,0))

    def test_native_transcript(self):
        # One complete panel here. Run scalar.py to check both schedules, both
        # cohorts' random tapes and both additional rule conditions.
        seed,schedule,condition=s.SEEDS[0],s.SCHEDULES[0],s.CONDITIONS[0]
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            row=s.check_one(s.score.build(folder),s.observer(folder),s.specimens(),
                            seed,schedule,condition)
        expected=json.loads((HERE/'scalar.json').read_bytes())['results']
        self.assertEqual(row,expected[f'{seed}_{condition}_{schedule}'])

    def test_unreachable_normalization(self):
        table=s.rivals.evolved(s.reference(1),True)
        changed=recent_check.cleaned(table)
        self.assertNotEqual(table,changed)
        for left,right in zip(table,changed,strict=True):
            for col in range(3):
                self.assertEqual(left[col][:2],right[col][:2])
                if col==1 or not left[col][0]:
                    self.assertEqual(right[col][1],right[col][2])
                else:
                    self.assertEqual(left[col],right[col])

    def test_exact_short_limits(self):
        # All 340 strings times two possible starts. A fresh action map
        # at each tick allows active choice of informative gathers.
        self.assertEqual(short_bound.exhaustive(),
                         dict(first2=340,later2=274,later3=66))
        recorded=json.loads((HERE/'short_bound.json').read_bytes())
        for name,seed in zip(('discovery','confirmation'),s.SEEDS,strict=True):
            for schedule in s.SCHEDULES:
                paths=s.generate(seed,schedule,'change')
                self.assertEqual(short_bound.caps_for(paths),recorded[name]['caps'][schedule])
