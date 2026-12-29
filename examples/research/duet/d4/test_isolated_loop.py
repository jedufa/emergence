"""Portable readout checks. No native build or private records needed."""
import json
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from examples.research.duet.d4 import isolated_loop as p

EVIDENCE = p.r.HERE/'data/isolated_loop'


class IsolatedLoop(unittest.TestCase):
    def test_prefix_and_window(self):
        energy = [10,12,16,15,19,17,20,22]
        state = [0,10,2,14,1,18,-1,21,1]
        for i,v in enumerate(energy):
            self.assertEqual(p.update(state[i],v),state[i+1])
        self.assertEqual([p.signal(m,energy,state) for m in p.MODES],
                         [1,0,22,2,19,-1,0,-1,2,5])
        self.assertEqual(p.signal('lag7',energy[:6],state[:7]),-1)
        self.assertEqual(p.signal('constant',energy[:7],state[:8]),30)
        self.assertEqual(p.signal('six',[],[0]),0)
        self.assertEqual(p.update(-30,1000),1023)

    def test_joint_signal(self):
        b = [0]*p.length(2)
        b[0] = b[10] = b[7] = 1
        b[9] = b[21] = -1
        self.assertTrue(p.motif(b))
        for index,value in ((0,0),(10,-1),(7,0),(9,1),(21,0),(19,1)):
            changed = b.copy()
            changed[index] = value
            self.assertFalse(p.motif(changed))

    def test_maps(self):
        rows = p.audit.rows(p.r.HERE/'data/discovery/structure/structure.csv')
        original, = (x for x in rows if x['seed']==str(p.SEED) and x['layout']=='rotating_scattered')
        maps = [p.hazards(k) for k in range(3)]
        self.assertEqual(len({x[0] for x in maps}),3)
        for table in maps:
            self.assertEqual(len(table),48)
            self.assertEqual({sum(t) for t in table},{int(original['hazards_high'])})

    def test_public(self):
        self.assertEqual(p.check(EVIDENCE),json.loads((EVIDENCE/'summary.json').read_text()))
        self.assertFalse({'slot','uid','site','rank','alleles','donor'} & set(p.COLS))
        rows = p.audit.rows(EVIDENCE/'populations.csv')
        def read(mode):
            row = next(x for x in rows if x['mode']==mode)
            return {k:int(row[k]) for k in p.COLS[4:]}
        intact, lag = read('intact'), read('lag7')
        for change in (dict(paid=lag['ticks']+1),dict(net=lag['net']+1),
                       dict(shadow_actions=lag['shadow_scores']+1),
                       dict(shadow_scores=lag['shadow_input']+1),
                       dict(shadow_eligible=intact['ticks']+1),
                       dict(intact_gather=lag['shadow_actions']+1),
                       dict(intact_energy_down=lag['diverged']+1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                p.validate({**lag,**change},intact,'lag7')


if __name__ == '__main__':
    unittest.main()
