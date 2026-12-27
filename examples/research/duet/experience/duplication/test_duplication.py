"""Small checks of paired accounting, tie resolution, copy arithmetic and causal subsets."""
from fractions import Fraction
from itertools import islice,product
import unittest

from examples.research.duet.experience.duplication import analyze as a
from examples.research.duet.experience.duplication.activation import audit as v, subsets
from examples.research.duet.experience.duplication.access.decisions import tighter, residual, past


class Panel(unittest.TestCase):
    def setUp(self):
        self.rows = list(islice(a.read(a.DATA/'panel.csv'),3))
        self.seeds = a.r.SEEDS[:1]
        a.check(self.rows,self.seeds)

    def test_incomplete_or_repeated(self):
        for rows in (self.rows[:-1],self.rows[::-1],self.rows+[self.rows[-1]]):
            with self.assertRaises(ValueError):
                a.check(rows,self.seeds)

    def test_faulty_receipt(self):
        with self.assertRaisesRegex(ValueError,'dead population'):
            a.audit(dict(self.rows[0],normal_sha256='0'*64))

    def test_early_output(self):
        with self.assertRaisesRegex(ValueError,'instant readout'):
            a.audit(dict(self.rows[1],eligible=1,populated=1,placed=1,first_mark=1,first_open=2))

    def test_no_probes(self):
        self.assertEqual(a.score(self.rows[0],'response'),Fraction(0))
        self.assertEqual(a.score(self.rows[0],'depth'),Fraction(0))

    def test_extinct_after_probes(self):
        row = dict(active=0,probes=3,changes=1)
        self.assertEqual(a.score(row,'response'),Fraction(0))
        self.assertEqual(a.score(row,'partial'),Fraction(1,3))
        self.assertEqual(a.score(dict(row,active=1),'response'),Fraction(1,3))

    def test_sign_test(self):
        self.assertEqual(a.compare([0,0]),[0,0,2,0.,1.,1.,0])
        self.assertEqual(a.compare([1]*9)[4:],[1/256,1/32,1])
        self.assertEqual(a.compare([-1]*9)[4:],[1/256,1/32,0])


class Decision(unittest.TestCase):
    def test_tie_breaks(self):
        p = (0,)*7
        u = (0,1,0,0,0,0,0)
        self.assertIsNone(tighter.witness(((p,0),(p,1))))
        self.assertEqual(tighter.possible((p,0),(u,1),p),(0,))
        self.assertEqual(tighter.possible((p,0),(u,1),u),(1,))

    def test_enumerated_winners_not_excluded(self):
        p = (0,2,-1,-1,-1,-1,-1)
        q = (0,-1,1,0,0,-1,0)
        edit = (0,1,0,0,0,0,1)
        for scores in product((-1,0,1),repeat=7):
            def winner(x):
                return max(range(7),key=lambda j:scores[j]+x[j])
            self.assertIn(winner(edit),tighter.possible((p,winner(p)),(q,winner(q)),edit))

    def test_no_edit_and_output_only(self):
        for u,x,m in product(range(-6,7),(-1,0,1),range(-3,4)):
            self.assertEqual(residual.change(u,x,x,m),m*x)

    def test_new_history_distinction(self):
        # The old gather vote reads -A. Give its spare one link to the previous B.
        wires = ((-1,()),(0,((0,-1),)))+((0,()),)*3
        motors = ((0,0,0,0,0,2,0),)+((0,)*7,)*4
        def read(seq,pos):
            return past.dense((wires,motors),seq,0,pos,1,(0,0,0,0,0,50,0))
        left,right = read((1,1,1),2),read((1,1,16),2)
        self.assertEqual(left[0][:-1],right[0][:-1])
        self.assertEqual((left[0][-1],right[0][-1]),(0,1))
        self.assertEqual((left[1],right[1]),(0,5))
        self.assertEqual(read((1,1,1),11),read((1,1,16),11))

    def test_input_only(self):
        for u,x,y in product(range(-6,7),(-1,0,1),(-1,0,1)):
            self.assertEqual(residual.change(u,x,y,0),int(u/2)*(y-x))


class Trace(unittest.TestCase):
    def test_tags(self):
        row = dict(unit='1',original='1 0',current='1 1',control='0 1')
        self.assertFalse(v.changed(row))
        self.assertTrue(v.changed(dict(row,current='2 1')))
        with self.assertRaises(ValueError):
            v.changed(dict(row,current='1 2'))

    def test_joint_and_redundant(self):
        e = dict(seed='1',mode='1',step='23',uid='456',real='5',blank='0')
        pair = [dict(add='5',restore='5',writer='422',written='16')]*2
        self.assertEqual(subsets.cases(e,pair,'0555')[-4:],['1 2',2,1,0])
        joint = [dict(x,add='0',restore='0') for x in pair]
        self.assertEqual(subsets.cases(e,joint,'0005')[-4:],['3',0,0,1])
        with self.assertRaisesRegex(ValueError,'earlier swaps'):
            subsets.cases(e,joint,'0555')

    def test_reported_zero_hop(self):
        events,rows = v.archive(v.DATA)
        e = next(e for e in events if v.key(e)==(3954842236,1))
        case = rows[v.key(e)]
        v.validate(e,case,{})
        with self.assertRaisesRegex(ValueError,'fresh silent'):
            v.validate(e,[dict(w,add='5') if w['hops']=='0' else w for w in case],{})
