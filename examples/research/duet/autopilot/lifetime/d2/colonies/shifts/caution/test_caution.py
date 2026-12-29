"""Small algebraic, physical and executable cross-checks for the pending comparison."""
from collections import deque
from decimal import Decimal
from fractions import Fraction as F
from itertools import combinations
import json
from math import comb
import unittest

from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.theory import rates
from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.trials import rivals
from . import check, limit, panel as p


class Pending(unittest.TestCase):
    def test_driver(self):
        actual=check.report()
        self.assertEqual(actual,json.loads((p.HERE/'check.json').read_bytes()))

    def test_stationary(self):
        actual=limit.report()
        self.assertEqual(json.loads(json.dumps(actual,default=str)),
                         json.loads((p.HERE/'limit.json').read_bytes()))
        for a,b in p.RATES:
            item=actual[f'p{a}_q{b}']
            for new,old in (('switch','switch'),('parity','odd')):
                baseline=rates.stationary(old,F(b,16),F(a,32))
                self.assertEqual(baseline['resumption'],item[new]['returns'])
                self.assertEqual(baseline['net_per_tick'],item[new]['energy'])
                self.assertEqual(baseline['signed'],item[new]['signed'])
            if a==0 or b==8:
                self.assertEqual(item['break_even'],0)
            if b==8:
                self.assertEqual(item['pending']['returns'],F(1,2))
        self.assertEqual(actual['p1_q1']['break_even'],F(860160,8177821))

    def test_sign_threshold(self):
        for n in range(25):
            for i in range(n+1):
                ans,small=p.sign(i,n-i)
                tail=sum(comb(n,k) for k in range(min(i,n-i)+1))
                exact=min(F(1),F(2*tail,2**n))
                self.assertEqual(small,exact<F(1,40))
                self.assertAlmostEqual(float(ans),float(exact),10)
        # No underflow on the most asymmetric possible panel.
        self.assertGreater(Decimal(p.sign(p.SIZE,0)[0]),0)

    def test_fee_can_be_lethal(self):
        # Six harmful meals cost 60. Three rests leave 1 unpriced,
        # but subtracting 9/8 more kills on the third rest.
        tape=[(2*(i%2)-1,0,0,0,-1) for i in range(6)]+[(1,0,0,0,-1)]*3
        free=check.replay(tape,(-1,0))[0]
        charged=check.replay(tape,(-1,0),fee=1)[0]
        self.assertEqual((free['survived'],free['net8']),(1,-504))
        self.assertEqual((charged['survived'],charged['net8']),(0,-513))

    def test_contrasting_actions(self):
        def decisions(table,path):
            state=0
            actions=[]
            for cue,pays in path:
                eat,no,yes=table[state][cue+1]
                state=yes if eat and pays else no
                actions.append(eat)
            return actions
        hold=check.pending_table(0)
        switch=rivals.competitor('update',0)
        odd=rivals.competitor('odd',0)
        meal=(-1,1)
        gap=(0,0)
        rest=(1,0)
        bad=(-1,0)
        for pays in (0,1):
            # Toggling on a loss during uninterrupted feeding.
            path=[meal,bad,gap,(1,pays)]
            self.assertEqual(decisions(hold,path),[1,1,0,1])
            self.assertEqual(decisions(switch,path),[1,1,0,0])
            # Toggling after two gaps and no intermediate meal.
            path=[meal,gap,rest,gap,bad,gap,(1,pays)]
            self.assertEqual(decisions(hold,path),[1,0,0,0,1,0,0])
            self.assertEqual(decisions(odd,path),[1,0,0,0,1,0,1])

    def test_exact_policy_requires_eight(self):
        # Additional representational check. Six initial rests on positive
        # cues leave the initial state and energy 58. After the mandatory
        # first blank, generate histories ending in a signed cue. Both
        # meal outcomes are possible. Even after charging for the entire
        # history, leave enough energy for any distinguishing suffix.
        table=check.pending_table(0)
        todo=deque([(table[0][1][1],False,57)])
        seen=set()
        reach=set()
        while todo:
            state,after_signed,energy=todo.popleft()
            if (state,after_signed) in seen:
                continue
            seen.add((state,after_signed))
            if after_signed:
                self.assertGreater(energy,21)
                reach.add(state)
            for cue in ((-1,0,1) if after_signed else (-1,1)):
                take,low,high=table[state][cue+1]
                todo.append((low,bool(cue),energy-(10 if take else 1)))
                if take:
                    todo.append((high,True,energy+6))
        self.assertEqual(len(reach),8)
        for u,v in combinations(reach,2):
            if (u^v)==4:
                # A common harmful harvest makes mode guesses differ.
                offer=2*(u%2)
                self.assertEqual((table[u][offer][0],table[v][offer][0]),(1,1))
                u,v=table[u][offer][1],table[v][offer][1]
            if u%2==v%2:
                u,v=table[u][1][1],table[v][1][1]
            self.assertNotEqual(table[u][0][0],table[v][0][0])

    def test_post_hoc_crossover(self):
        # Sign of parity's coefficient minus pending's coefficient, at
        # t=15/16, h=1/5. Check the algebra and bound the unique root.
        t,h=F(15,16),F(1,5)
        a,c=2-t*(1-h),1+h

        def value(r):
            return 10000*r-9*r*r-7776
        for r in (F(1),F(7,8),F(0)):
            even=limit.components(t,r,h)[1]
            protected=limit.components(1,0,h)[1]-limit.components(t,0,h)[1]
            parity=limit.components(1,r*r,h)[1]
            d=a*(a*a-t*t*h*h*r)*c*(c*c-h*h*r*r)
            self.assertEqual((parity-even-protected)*d*5120,2*h*h*r*value(r))
        self.assertGreater(value(1-2*F(1109275,10000000)),0)
        self.assertLess(value(1-2*F(1109276,10000000)),0)
