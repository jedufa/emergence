"""Small independent checks on the analytical T1 control."""
from fractions import Fraction as F
from itertools import permutations, product
import json
from pathlib import Path
import unittest

from . import boundary, states, value

HERE=Path(__file__).resolve().parent
OFFERS=HERE.parent/'offers.txt'


def saved(name):
    return json.loads((HERE/(name+'.json')).read_bytes())


class T1Limit(unittest.TestCase):
    def test_information(self):
        ans=value.diagnostic()
        self.assertEqual(ans['action_pairs'],86)
        self.assertEqual(value.first(F(1,2),1),(F(31,2),F(7,2)))
        self.assertEqual(ans['three_state_shortfall']['1/2'],
                         dict(energy=F(1,80),middle_hits=F(1,560)))
        self.assertEqual(json.loads(json.dumps(ans,default=str)),saved('value'))

    def test_first_sampling_thresholds(self):
        for metric,threshold in enumerate((F(9,37),F(1,5))):
            for direction in (-1,0,1):
                prior=threshold+direction*F(1,1000)
                gain=value.first(prior,1)[metric]-value.first(prior,0)[metric]
                self.assertEqual((gain>0)-(gain<0),direction)
        # With one uncertain opportunity left a fair gather loses energy.
        self.assertEqual(value.first(F(1,2),4),(5,2))
        self.assertEqual(value.first(F(1,2),0),(6,2))

    def test_no_short_run_even_without_birth_condition(self):
        for n in (1,2,3):
            for actions in product((0,1),repeat=n):
                for edge in product(range(n),repeat=n):
                    for i in range(n):
                        self.assertNotEqual(states.trace(actions,edge,i,5),states.GOAL)

    def test_exact_identity(self):
        result=states.report()
        self.assertEqual(json.loads(json.dumps(result)),saved('states'))
        classes=states.certificate()
        self.assertEqual(len(classes),6)
        g=states.EXAMPLE
        labels=states.identity(g,classes)
        self.assertEqual(labels,(0,3,1,2))
        fixed,_=states.template(labels)
        for j in range(60):
            changed=g^(1<<j)
            self.assertEqual(states.identity(changed,classes) is None,bool(fixed&(1<<j)))
            if not fixed&(1<<j):
                self.assertEqual(states.replay(changed),states.replay(g))

    def test_disjoint_templates(self):
        codes=[states.template(p) for p in permutations(range(4))]
        for i,(m,x) in enumerate(codes):
            self.assertEqual(m.bit_count(),38)
            self.assertEqual(x&m,x)
            for n,y in codes[:i]:
                self.assertTrue((x^y)&m&n)

    def test_scope(self):
        self.assertEqual(boundary.report(OFFERS),saved('boundary'))
        # Removing the phase labels cannot alter any decisions or payments.
        for path in boundary.load(OFFERS.read_bytes()):
            hidden=[(cue,pays,None) for cue,pays,_ in path]
            for mode in ('sample','second_only','every_start'):
                self.assertEqual(boundary.trace(path,mode),boundary.trace(hidden,mode))

    def test_no_passive_feedback(self):
        # The second packet after a harmful start is skipped by both
        # schedule-aware controls. Varying the hidden food cannot be sensed.
        def block(pays):
            return [(cue,int(cue>0 or (not cue and pays)),0)
                    for cue in (0,-1,0,1,0,1,-1,0)]
        a=block(False)*3
        b=block(False)+block(True)+block(False)
        for mode in ('second_only','every_start'):
            self.assertEqual(boundary.trace(a,mode),boundary.trace(b,mode))
        self.assertNotEqual(boundary.trace(a,'sample'),boundary.trace(b,'sample'))
