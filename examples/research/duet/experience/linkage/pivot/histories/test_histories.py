"""Small checks for matching, deduplication, clipping and tied maxima."""
from itertools import product
import unittest

from examples.research.duet.experience.linkage.pivot.histories import analyze
from examples.research.duet.experience.linkage.pivot.dissect import analyze as decision
from examples.research.duet.experience.origin_link import trace


class Histories(unittest.TestCase):
    def test_project(self):
        observations={(5,3,7):(4,2,500),(5,3,6):(1,2,510),(2,3,4):(1,3,520),(3,):(9,1,700)}
        self.assertEqual(analyze.project(observations,2),{(5,3):(5,2,500),(2,3):(1,3,520)})

    def test_splits(self):
        old=((1,-1),(0,-1),0)
        changed=((1,0),(0,1),1)
        quiet=((-1,-1),(0,-1),0)
        examples={(3,2):(old,old),(3,1):(old,changed),(3,0):(old,quiet),(4,1):(old,quiet)}
        counts,pairs=analyze.survey(examples,False)
        self.assertEqual((counts["classes"],counts["multiple"],counts["actions"]),(2,1,1))
        self.assertEqual(pairs["actions"],((3,0),(3,1)))
        reverse,proof=analyze.survey(examples,True)
        self.assertEqual((reverse["multiple"],proof),(0,{}))
        self.assertEqual(analyze.survey({},False)[0]["distinct"],0)

    def test_score_without_choice(self):
        old=((1,1),(0,-1),0)
        tied=((-1,1),(0,0),0)
        changed=((1,-1),(0,-1),0)
        examples={(3,2):(old,old),(3,1):(old,tied),(3,0):(old,changed)}
        counts,pairs=analyze.survey(examples,False)
        self.assertEqual((counts["signs"],counts["contrasts"],counts["actions"]),(1,1,0))
        self.assertEqual(set(pairs),{"signs","contrasts"})

    def test_sparse_replay(self):
        n=6
        strand=[(i%7)-3 for i in range(len(trace.layout(n)))]
        v=dict(native=[0,-16,11,0,96,23,-91],gain=96,low=dict(strands=[strand,[]]))
        settings=decision.decode(v["low"])
        score=analyze.context(v,"low")
        for seq in product((1,500,1023),repeat=n):
            h,values=decision.evaluate(*settings,dict(v,balances=seq))
            expected=(tuple(map(trace.sign,h)),tuple(q-values[0] for q in values),
                      values.index(max(values)))
            self.assertEqual(score(seq),expected)


if __name__=="__main__":
    unittest.main()
