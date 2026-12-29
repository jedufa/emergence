"""Small transmission examples and public checks. No simulator is launched."""
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from examples.research.duet.d4 import origins as o


EMPTY = 0,(0,)*22,None,0


def copy(n,changes):
    bases = [0]*22
    for i,value in changes.items():
        bases[i] = value
    return n,tuple(bases)


class Origins(unittest.TestCase):
    def test_combinations_and_losses(self):
        a,b = copy(1,{0:1}),copy(2,{10:1,17:1,19:-1})
        self.assertEqual(o.phenotype([a,EMPTY]),0)
        self.assertEqual(o.phenotype([EMPTY,b]),0)
        self.assertEqual(o.phenotype([a,b]),2)
        self.assertEqual(o.phenotype([a,a]),0)
        self.assertEqual(o.phenotype([a,copy(2,{10:1,19:-1})]),1)
        self.assertEqual(o.phenotype([a,copy(2,{10:1,19:-1,17:-1})]),1)
        self.assertEqual(o.phenotype([a,copy(2,{10:-1,19:1,17:-1})]),2)

    def test_prefix_and_row_growth_are_distinct(self):
        short = (*copy(1,{0:1}),None,0)
        pair = [copy(2,{0:1,10:1}),EMPTY[:2]]
        a = o.ancestral([short,EMPTY],pair,2,300,0,False)
        b = o.ancestral(a,pair,3,400,-1,True)
        c = o.ancestral(b,pair,4,500,-1,False)
        d = o.ancestral(c,[copy(2,{0:1,10:1,17:1}),EMPTY[:2]],5,600,-1,True)
        self.assertEqual([x[0][3] for x in (a,b,c,d)],[0,3,3,5])
        self.assertEqual([x[0][2] for x in (a,b,c,d)],[(2,300,0,True)]*4)
        loss = o.ancestral(d,[short[:2],EMPTY[:2]],6,700,-1,False)
        self.assertEqual(loss[0][2:],(None,0))
        new = o.ancestral(loss,pair,7,800,-1,True)
        self.assertEqual(new[0][2],(7,800,0,False))

    def test_overlapping_pedigrees_and_early_loss(self):
        side = (*copy(2,{0:1,10:1,19:-1,17:1}),(2,30,0,False),6)
        pair = [side,EMPTY]
        live = {k:(2,v,pair) for k,v in enumerate([4,8,12,8])}
        data = o.lineages(live,[3,3,6,7])
        self.assertEqual(data['first_tick_descendants'],0)
        self.assertEqual(data['entry_roots'],2)
        self.assertEqual(data['earliest_entry_root'],6)
        self.assertEqual(data['strands'],4)
        self.assertEqual(data['growths'],1)
        live[0] = 2,3,pair
        data = o.lineages(live,[3,3,6,7])
        self.assertEqual(data['first_tick_descendants'],1)
        self.assertEqual(data['first_tick_roots_at_entry'],2)

    def test_counter_and_duplication(self):
        # Use a synthetic 1+0 pair. The growing strand copies the signed
        # sensor and self-link. No motor or forward edge is supplied.
        parent = (*copy(1,{0:-2,9:1}),None,0)
        child = [copy(2,{0:-2,9:1,10:-1,21:1}),EMPTY[:2]]
        k = o.key(7,23)
        uid = next(i for i in range(1,1000)
                   if o.strand(k,i,0,1,parent[1])[:2]==(2,parent[1])
                   and not o.strand(k,i,1,0,EMPTY[1])[0])
        bits = o.fold(o.draw(k,0x71cf02,uid,0))&3
        def verify(draw,values,twin=0):
            o.spot(7,23,uid,draw,[parent,EMPTY],values,0,twin)
        verify(bits,child)
        with self.assertRaisesRegex(ValueError,'parental draw'):
            verify(bits^1,child)
        with self.assertRaisesRegex(ValueError,'duplication'):
            verify(bits,[copy(2,{0:-2,9:1,10:1,21:1}),EMPTY[:2]])
        with self.assertRaisesRegex(ValueError,'duplication'):
            verify(bits,child,-1)

    def test_public(self):
        folder = o.r.HERE/'data/origins'
        summary = o.check(folder)
        self.assertEqual(summary,o.r.assist.load(folder/'summary.json'))
        self.assertEqual(set(summary),set(o.FAMILIES))
        for file in o.FILES:
            names = set(o.audit.rows(folder/file)[0])
            self.assertFalse(names & {'seed','uid','parent_id','child_id','slot','site','genome'})


if __name__=='__main__':
    unittest.main()
