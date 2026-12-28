"""Small non-dispatching policy checks. All examples are artificial."""
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pilot
from . import policy as P
from .diagnose import CUBE, reasoning
from .engine import checked_plan, init, summaries


class Selection(unittest.TestCase):
    def test_limit_and_disjoint_coverage(self):
        rows = [dict(seed=i,living=1,end=1,forecast=int(i!=19)) for i in range(40)]
        rows.extend([dict(seed=80,living=0,end=None),dict(seed=81,living=3,end=0)])
        a=P.select(rows,24)
        self.assertEqual(len(set(a)),24)
        self.assertEqual(a[0],19)
        self.assertEqual(a,P.select(rows[::-1],24))
        self.assertFalse(set(a)&{80,81})
        self.assertEqual(P.select(rows,0),[])

    def test_capacity_and_event_eligibility(self):
        b=[dict(uid=i,tick=i,copies=int(i==1),pedigree=int(i in (1,2))) for i in range(1,10)]
        frames=[dict(living=n) for n in [24,10,5,8,7,10,11,512,512,512]]
        n,g=P.targets(33,dict(births=b,frames=frames))
        self.assertEqual(n,6)
        self.assertEqual(g['transmitted']['uid'],1)
        self.assertEqual(g['untransmitted']['uid'],2)
        self.assertEqual(g['pedigree']['pedigree'],0)
        self.assertEqual(len(set(a['uid'] for a in g.values())),4)
        self.assertTrue(all(x['uid']<=6 for x in g.values()))
        self.assertEqual(P.targets(33,dict(births=b[6:],frames=frames)),(0,{}))

    def test_hit_does_not_depend_on_any_sibling_event(self):
        for cancel,reserve,extra in product([0,8],repeat=3):
            screen=dict(sham=12,cancel=cancel,reserve=reserve,extra=extra)
            self.assertEqual(P.hit(screen),0 in (cancel,reserve,extra))
            self.assertEqual(P.stable(screen),cancel==reserve==0 and extra>0)

    def test_rank_and_repeats(self):
        base=dict(seed=55,group='coverage',event=dict(uid=71,pedigree=1),
                  hit=True,stable=True,repeats=[dict(match=False)])
        null=dict(base,hit=False,stable=False)
        conflict=dict(base,stable=False,repeats=[dict(match=True)]*4)
        self.assertEqual(sorted([conflict,null,base],key=P.rank),[base,conflict,null])
        e=dict(sham=11,cancel=0,reserve=0,extra=5,refund=0,escrow=7,no_mating=8)
        self.assertTrue(P.match(e,dict(e,no_mating=0,sham=4)))
        for k in P.CORE:
            self.assertFalse(P.match(e,dict(e,**{k:int(not e[k])})))

    def test_timing_probes_never_take_a_tick_from_another_agent(self):
        e=dict.fromkeys((*P.FACTORIAL,*P.ROUTES),0)
        e['sham']=3
        f=dict(child=dict(first_mating=dict(tick=40)),a=dict(first_mating=None),b=dict(first_mating=dict(tick=83)))
        r=dict(target=dict(tick=13,uid=99),family=f,local=[
            dict(uid=99,tick=13,action=-1),dict(uid=9,tick=14,action=5),
            dict(uid=99,tick=14,action=0),dict(uid=99,tick=15,action=2)])
        a=P.narrow(e,r)
        self.assertEqual(a,('no_mating_at_40','rest_at_15','no_mating_b_at_83'))
        e.update({k:0 for k in a})
        self.assertEqual(P.probes(e),list(a[:2]))
        e['rest']=55
        self.assertNotIn('rest_at_15',P.narrow(e,r))

    def test_parent_context_and_bound(self):
        e=dict.fromkeys((*P.FACTORIAL,*P.ROUTES),20)
        e.update(reserve=0,escrow=0,pay_a=0)
        self.assertEqual(P.probes(e),['pay_b'])
        self.assertGreaterEqual(P.PER_ORIGIN,1+4*(len(P.FACTORIAL)+len(P.ROUTES)*2+4*(len(P.CORE)+2)))
        self.assertNotEqual(P.fields(12),P.fields(13))

    def test_every_cube_has_exactly_the_twelve_matched_edges(self):
        inverse={v:k for k,v in CUBE.items()}
        for outcomes in product([0,47],repeat=8):
            e=dict(zip(CUBE.values(),outcomes))
            e.update(extra=47,cancel=e['reserve'])
            _,_,cube,_=reasoning(e)
            self.assertEqual(len({(q['off'],q['on']) for q in cube}),12)
            for pair in cube:
                lo,hi=inverse[pair['off']],inverse[pair['on']]
                self.assertEqual(sum(m!=n for m,n in zip(lo,hi)),1)
                self.assertEqual(sum(hi)-sum(lo),1)
                self.assertEqual(pair['effect'],int(bool(e[pair['on']]))-int(bool(e[pair['off']])))

    def test_mutually_exclusive_primary_classification(self):
        expected=['Joint dependence','Child presence','Parent payments','Alternative routes']
        for i,(escrow,refund) in enumerate(product([0,50],repeat=2)):
            e=dict.fromkeys(P.FACTORIAL,31)
            e.update(escrow=escrow,refund=refund,cancel=0,reserve=0)
            self.assertEqual(reasoning(e)[0],expected[i])
            e['extra']=0
            self.assertEqual(reasoning(e)[0],'Numbering sensitive')

    def test_plan_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'audit'
            d=P.plan(60000,128,90,3)
            init(root,d)
            self.assertEqual(checked_plan(root),d)
            self.assertEqual(pilot.status(root)['surveyed'],0)
            with self.assertRaises(ValueError):
                init(root,d)
            (root/'plan.json').write_text('{"first":0}')
            with self.assertRaises((ValueError,KeyError)):
                checked_plan(root)
        for args in [(0,0,1,1),(0,1,1000,1),(99999,2,0,1),(0,1,0,0),(0,True,0,1)]:
            with self.assertRaises(ValueError):
                P.plan(*args)
        self.assertTrue(pilot.overlapping(9999,2))
        self.assertFalse(pilot.overlapping(11536,1))

    def test_empty_inbox_preserves_the_denominator(self):
        d=P.plan(60000,1,90,3)
        rows=[dict(living=0,end=None,dev_ticks=200,dev_decisions=5100,challenge_ticks=0,challenge_decisions=0)]
        result=summaries(d,rows,[])
        self.assertEqual(result['summary']['starts'],1)
        self.assertEqual(result['summary']['ticks'],200)
        self.assertEqual(result['cases'],[])
