"""Small deterministic tests. No compilation or external work directory required."""
from collections import Counter
import json
import unittest
from . import native as w, audit as a, histories as h


class TransferTests(unittest.TestCase):
    def test_draw_and_reachable_alphabet(self):
        self.assertEqual(w.selection()['copies'],4)
        self.assertEqual(w.orientations(w.DRAW),[(0,1,2,3)])
        # A gather without a rise in state zero is reachable. A rise on blank is not.
        self.assertEqual(w.orientations(w.DRAW^(1<<12)),[])
        self.assertEqual(w.orientations(w.DRAW^(1<<18)),[(0,1,2,3)])
        self.assertFalse(w.orientations(467577862810277985))

    def test_schedule(self):
        for schedule in w.SCHEDULES:
            decoys=set()
            for seed in w.n.e.KEYS:
                first=None
                for sign,mode in w.CONDITIONS:
                    tape=list(w.tape(seed,schedule,sign,mode))
                    self.assertEqual(len(tape),66)
                    fixed=[(g,j,c,f) for g,j,c,_,_,f in tape]
                    if first is None:
                        first=fixed
                    self.assertEqual(first,fixed)
                    chunks=[]
                    for gap in range(13):
                        block=[v for v in tape if v[0]==gap]
                        if gap:
                            active=mode^int(5<=gap<=8)
                            self.assertEqual(block.pop(0)[:5],(gap,-1,0,sign,active))
                            sign*=(-1)**active
                            chunks.append(len(block))
                        else:
                            self.assertEqual(len(block),6)
                        self.assertEqual({v[3] for v in block},{sign})
                        for j in range(0,len(block),2):
                            self.assertEqual({v[2] for v in block[j:j+2]},{-1,1})
                    decoys.add((tape[0][5],tape[7][5]))
                    for j in range(0,12,4):
                        self.assertEqual(sorted(chunks[j:j+4]),
                            [4]*4 if schedule=='fixed' else [2,4,4,6])
            self.assertEqual(len(decoys),4)

    def test_two_replayed_events(self):
        for c in (-1,0,1):
            for d in (-1,0,1):
                for r in (False,True):
                    for s in (False,True):
                        after=(w.DRAW>>(12+4*(c+1)+2*r))%4
                        final=(w.DRAW>>(12+4*(3*after+d+1)+2*s))%4
                        self.assertEqual(a.truncated([(c,r),(d,s)]),final)
        self.assertNotEqual(a.truncated([(-1,False),(0,False)]),
                            a.truncated([(-1,True),(0,False)]))

    def test_matched_inputs(self):
        blank=dict(alive=1)
        ret=dict.fromkeys(a.MATCH,0)
        ret.update(alive=1,good=1,action=5,after=10)
        fact=([blank,ret],[(0,0)])
        edit=([blank,dict(ret,action=0,after=5)],[(0,2)])
        rows=[(1,-1),(1,0)]
        c,s=a.contrast(fact,edit,rows,1)
        self.assertEqual((c['net'],c['changed'],s),(5,1,'+'))
        edit[0][1]['health']=2
        with self.assertRaises(ValueError):
            a.contrast(fact,edit,rows,1)

    def test_published_counts(self):
        record=json.loads((w.HERE/'results.json').read_bytes())
        self.assertEqual(record['receipt']['selection'],w.selection())
        for data in record['results'].values():
            arms={k:Counter(v) for k,v in data['arms'].items()}
            self.assertEqual(data['tests'],a.summary(arms,data['pokes']))
            for name,c in arms.items():
                rows=[dict(zip(a.LIFE,row,strict=True)) for row in data['lives'][name]]
                self.assertEqual(len(rows),16)
                self.assertEqual(sum(r['net'] for r in rows),c['net'])
                self.assertEqual(sum(r['cause']!='live' for r in rows),c['deaths'])
                self.assertEqual(sum(r['signed'].count('+') for r in rows),c['correct'])
                for j in range(12):
                    self.assertEqual(sum(r['returns'][j]=='+' for r in rows),c[f'hit{j+1}'])
                    self.assertEqual(sum(r['returns'][j]!='.' for r in rows),c[f'reached{j+1}'])
                self.assertEqual(sum(data['bodies'][name]),c['net'])

    def test_match_levels(self):
        groups={key:Counter() for key in h.LEVELS}
        fields=((1,((1,True),(0,False)),-1),([1,2],3),(5,0))
        left=((-1,0),(fields,0,False,False))
        right=((1,1),((*fields[:2],(4,0)),1,True,True))
        h.compare([left,right],0,1,groups,{})
        self.assertEqual(groups['readings']['both_correct'],1)
        self.assertEqual(groups['features']['different_action'],1)
        self.assertEqual(groups['body']['pairs'],0)
        data=json.loads((w.HERE/'histories.json').read_bytes())
        self.assertEqual(data['plan'],w.digest((w.HERE/'HISTORIES.md').read_bytes()))
        for panel in data['panels'].values():
            c=panel['counts']
            self.assertEqual(c['readings']['different_action'],88)
            self.assertEqual(c['body']['different_action'],0)
            self.assertLessEqual(c['body']['pairs'],c['features']['pairs'])
            self.assertLessEqual(c['features']['pairs'],c['readings']['pairs'])

    def test_timeline(self):
        data=json.loads((w.HERE/'timeline.json').read_bytes())
        self.assertEqual((data['body'],data['schedule'],data['initial_sign']),(2,'fixed',-1))
        self.assertEqual([r['initial_mode'] for r in data['runs']],[0,1])
        for r in data['runs']:
            energy=data['initial_energy']
            sign,mode=-1,0
            turns=list(w.tape(w.n.e.KEYS[2],'fixed',-1,r['initial_mode']))
            for k,(v,t) in enumerate(zip(r['steps'],turns,strict=True)):
                self.assertEqual((v['gap'],v['offset'],v['cue'],v['paying'],v['mode']),t[:5])
                self.assertEqual((v['tick'],v['preference'],v['belief']),(k+1,sign,mode))
                energy+=v['delta']
                self.assertEqual(v['energy'],energy)
                if v['cue']==0:
                    if mode:
                        sign=-sign
                elif v['action']=='gather' and v['delta']<=0:
                    sign=-sign
                    mode^=1
                self.assertEqual((v['preference_after'],v['belief_after']),(sign,mode))
                self.assertEqual('edit' in v,v['gap']>0 and v['offset']==0)
                if 'edit' in v:
                    self.assertNotEqual(v['action'],v['edit']['action'])
                    self.assertNotEqual(v['correct'],v['edit']['correct'])
