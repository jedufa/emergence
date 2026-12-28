"""Duration fixtures with free arms, contradictory sums and full table checks."""
from itertools import combinations, combinations_with_replacement
import random
import unittest

if __package__:
    from . import sums as q
else:
    import sums as q


class Totals(unittest.TestCase):
    def test_synthetic_sums(self):
        random_source = random.Random(7312)
        for rep in range(20):
            costs = {k:random_source.randrange(10**8,2*10**8) for k in q.ARMS}
            work = {name:(arms,sum(costs[i] for i in arms)) for name,arms in q.STUDY.items()}
            out,rank = q.reduce_system(work)
            self.assertEqual(rank,12)
            self.assertEqual(out,q.subtract(work))
            self.assertEqual(out,{k:v for k,v in costs.items() if k not in (q.RF,q.WF)})
            del work['fresh_marks']
            out,_ = q.reduce_system(work)
            self.assertNotIn(q.LF,out)
            self.assertEqual(out,q.subtract(work))
            del work['exception']
            out,_ = q.reduce_system(work)
            self.assertNotIn(q.LB,out)
            self.assertIn(q.B,out)

    def test_bad_work(self):
        with self.assertRaisesRegex(ValueError,'inconsistent sum'):
            q.reduce_system(dict(a=((q.F,),3),b=((q.F,),5)))
        with self.assertRaisesRegex(ValueError,'integer work'):
            q.reduce_system(dict(a=((q.C,q.F),3),b=((q.F,q.B),3),c=((q.C,q.B),3)))
        with self.assertRaisesRegex(ValueError,'integer work'):
            q.reduce_system(dict(a=((q.F,),5),b=((q.F,q.C),3)))
        c = q.a.Cohort(100,{0:50,1:50,2:50},{q.C:10})
        with self.assertRaisesRegex(ValueError,'infeasible development'):
            q.development(c,{}, {q.C:1})

    def test_one_exception(self):
        c = q.a.Cohort(64,dict.fromkeys(range(3),64))
        c.alive.update(dict.fromkeys(q.s.SIX,4))
        c.alive[q.LB] = 1
        self.assertIsNone(q.exception(c))
        for i,k in enumerate(q.s.SIX):
            c.shared[frozenset((q.LB,k))] = i%2
        self.assertEqual(list(q.exception(c).values()),[0,1]*3)

    def test_marked_table(self):
        groups = {}
        for masks in combinations_with_replacement(range(8),5):
            c = q.a.Cohort(5,{2:5})
            rules = q.F,q.WF,q.RF
            for i,k in enumerate(rules):
                c.alive[k] = sum((x>>i)&1 for x in masks)
            for i,j in combinations(range(3),2):
                k = frozenset((rules[i],rules[j]))
                c.shared[k] = sum((x>>i)&(x>>j)&1 for x in masks)
            values = tuple(c.alive.values())+tuple(c.shared.values())
            rows = groups.setdefault(values,(c,[]))[1]
            rows.append((masks.count(3),masks.count(5),sum(x in (2,4,6) for x in masks)))
        for c,rows in groups.values():
            bounds = q.marks(c)
            for label,seq in zip(('intact_and_all_without_row3','intact_and_row3_without_all',
                                  'either_removal_but_not_intact'),zip(*rows,strict=True),strict=True):
                self.assertEqual(bounds[label],[min(seq),max(seq)])


if __name__ == '__main__':
    unittest.main()
