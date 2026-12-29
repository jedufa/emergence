"""Offline checks for the held-out protocol, requiring no private frames."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from examples.research.duet.d4 import held_loop as h

EVIDENCE = h.r.HERE/'data/held_loop'


class HeldLoop(unittest.TestCase):
    def test_decision_rule(self):
        positive = h.contrasts(2,2,1,1)
        tied = h.contrasts(0,0,0,0)
        self.assertTrue(h.rule([positive]*8+[tied]*4)['reproduced'])
        self.assertFalse(h.rule([positive]*7+[tied]*5)['reproduced'])
        self.assertFalse(h.rule([positive]*8+[h.contrasts(-5,1,0,0)]*4)['reproduced'])
        self.assertFalse(h.rule([h.contrasts(1,1,2,-1)]*12)['reproduced'])
        self.assertFalse(h.rule([h.contrasts(1,1,-1,1)]*12)['reproduced'])

    def test_readouts(self):
        seq = [30,26,26,21,21,17,17,17,20,20,25,25,21,19,21,16,14,9,6,6,2,8,7,9,4,3,7,7,7]
        def replay(history):
            v = 0
            for value in history:
                v = min(1023,max(-1023,value-v))
            return v
        states = [replay(seq[:i]) for i in range(len(seq)+1)]
        for t in range(len(seq)+1):
            history = seq[:t]
            for arm in h.MODES:
                inputs = history.copy()
                changed = clipped = False
                if arm in h.LAGS and t>=7:
                    new = inputs[-6] if arm=='flatten' else inputs[-7]*2-inputs[-6]
                    changed,clipped = max(1,new)!=inputs[-7],new<1
                    inputs[-7] = max(1,new)
                elif arm in h.WINDOWS:
                    inputs = inputs[-h.WINDOWS[arm]:] if arm!='zero' else []
                elif arm=='parity':
                    inputs = [30]*t
                self.assertEqual(h.reading(arm,history,states[:t+1]),
                                 (h.sign(replay(inputs)),changed,clipped))

    def test_design(self):
        rows = h.audit.rows(h.r.HERE/'data/discovery/structure/structure.csv')
        original, = (x for x in rows if x['seed']==str(h.SEED) and x['layout']=='rotating_scattered')
        first = set()
        for m in h.MAPS:
            self.assertTrue(1<=h.phase(m)<=255)
            risk = h.hazards(m)
            first.add(risk[0])
            self.assertEqual(len(risk),49)
            self.assertEqual({sum(v) for v in risk},{int(original['hazards_high'])})
        self.assertEqual(len(first),12)
        for d in range(8):
            for s in range(6):
                self.assertEqual(Counter((s+d+m)%6 for m in h.MAPS),{k:2 for k in range(6)})

    def test_sensitivity(self):
        groups = [Counter(alive4=a,alive32=b) for a,b in [(1,2),(-2,-3),(1,-1)]]
        report = h.sensitivity(dict(start=groups))['start']['alive_difference']
        self.assertEqual(report['total'],2)
        self.assertEqual(report['within'],h.directions([-1,1,2]))
        self.assertEqual(report['omitted'],h.directions([3,1,0]))

    def test_public(self):
        self.assertEqual(h.check(EVIDENCE),json.loads((EVIDENCE/'summary.json').read_text()))
        self.assertFalse({'slot','uid','site','rank','alleles','donor'} & set(h.COLS))
        rows = h.audit.rows(EVIDENCE/'populations.csv')
        def read(mode):
            row = next(x for x in rows if x['mode']==mode)
            return {k:int(row[k]) for k in h.METRICS}
        intact,lag = read('intact'),read('flatten')
        for change in (dict(paid=lag['ticks']+1),dict(net=lag['net']+1),dict(path_clips=1),
                       dict(shadow_actions=lag['shadow_scores']+1),dict(shadow_clips=1),
                       dict(shadow_scores=lag['shadow_input']+1),
                       dict(shadow_eligible=intact['ticks']+1),
                       dict(intact_gather=lag['shadow_actions']+1),
                       dict(intact_energy_down=lag['diverged']+1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                h.validate({**lag,**change},intact,'flatten')


if __name__ == '__main__':
    unittest.main()
