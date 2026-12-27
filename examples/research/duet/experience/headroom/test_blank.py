"""Check ancestry tracking and lag-specific removals on prescribed histories."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.headroom import blank, lineage


class AncestryTest(unittest.TestCase):
    def events(self):
        # A first input edit is lost to shrinkage. A later one persists
        # through a clipped proposal, with its original acquisition tag.
        edits = [(0,1,-2,0,0), (1,0,0,0,1), (0,1,-1,0,0), (1,1,0,0,1),
                 (1,1,0,1,2), (1,1,0,2,3), (1,1,0,3,3)]
        return [dict(copy=0,child=257+i,tick=i+1,side=0,parent=256+i,source=0,
                     previous=n,width=w,resize=4 if w>n else 30 if w<n else 560,
                     point=k,before=x,after=y) for i,(n,w,k,x,y) in enumerate(edits)]

    def test_loss_and_reacquisition(self):
        counts,origins = blank.rebuild(self.events(),0,263,7,[3]+[0]*9)
        self.assertEqual(origins,[(260,4,0)]+[None]*9)
        self.assertEqual(counts["proposals"],6)
        self.assertEqual(counts["changes"],4)
        self.assertEqual(counts["deletions"],1)

    def test_corruption(self):
        events = self.events()
        for i,k,v in [(0,"parent",0),(0,"point",0),(1,"resize",50),
                      (1,"before",2),(3,"after",3),(5,"tick",5),(6,"side",1)]:
            bad = deepcopy(events)
            bad[i][k] = v
            with self.assertRaises(ValueError):
                blank.rebuild(bad,0,263,7,[3]+[0]*9)

    def test_seven_steps(self):
        s = [0]*blank.length(7)
        s[0] = 1
        for i in range(6):
            s[blank.length(i+1)+9+2*i] = 1
        s[blank.length(6)+2+5] = 1
        copies = [(s,{}),(s,{})]
        rows,d = lineage.express(copies,"full")
        self.assertEqual(d,7)
        self.assertEqual(list(blank.paths(rows)),[tuple(range(7))])
        self.assertEqual(blank.pair(rows,[0]*7,123),(0,5))
        for key in blank.components(tuple(range(7))):
            edited = blank.remove(copies,key)
            self.assertEqual(blank.pair(edited,[0]*7,123),(0,0))
        self.assertEqual(blank.pair(lineage.express(copies,"full")[0],[0]*7,123),(0,5))


if __name__=="__main__":
    unittest.main()
