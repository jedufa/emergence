"""Partial accounting keeps failures separate and does not use a held row."""
from pathlib import Path
import random
import unittest

if __package__:
    from . import partial as p
else:
    import partial as p


class Identification(unittest.TestCase):
    def test_linear_queries(self):
        rng = random.Random(131)
        for _ in range(10):
            actual = {k:rng.randint(10**8,2*10**8) for k in p.q.ARMS}
            work = {k:(p.q.STUDY[k],sum(actual[x] for x in p.q.STUDY[k])) for k in p.SUBSET}
            for k,weights in p.CONTRASTS.items():
                answer = p.identify(weights,work)
                if k in ('blank_substitution','fresh_substitution'):
                    self.assertIsNone(answer)
                else:
                    self.assertEqual(answer,sum(w*actual[x] for x,w in weights.items()))
            with self.assertRaisesRegex(ValueError,'uncancelled'):
                p.comparison({p.B:1,p.F:-1},None,work)

    def test_reuse(self):
        self.assertEqual(p.reuse_bound((p.B,p.F,p.XF,p.C),7),7)
        with self.assertRaises(ValueError):
            p.reuse_bound((p.B,p.XB,p.XF,p.C),7)

    def test_censoring(self):
        # Left durations [H,3,7], right [4,5,7]. Two shared failures
        # have a difference of -2. Summing all failures gives -6.
        c = p.q.a.Cohort(3,{0:3},{p.B:1,p.LB:0})
        work = {'x':((p.B,),p.H+10),'y':((p.LB,),16)}
        z = p.comparison(p.CONTRASTS['blank_substitution'],c,work)
        self.assertEqual(z['failure_work_delta'],-6)
        self.assertEqual(z['failure_count_delta'],-1)

    def test_old_prefix_boundary(self):
        data = p.q.a.v.verify()
        c,work,savings = p.extract(data,2048)
        self.assertEqual(set(work),p.PREFIX)
        data['later_panel'] = data['blank2048']
        self.assertEqual(p.extract(data,2048),(c,work,savings))

    def test_saved(self):
        r = p.generate()
        self.assertEqual(p.q.a.v.read(Path(__file__).with_name('partial.json')),
                         p.json.loads(p.json.dumps(r)))
        self.assertEqual(r['larger_gap_min'],608745)
        self.assertEqual({(x['blank_gap']>0,x['fresh_gap']>0) for x in r['illustrations']},
                         {(True,True),(False,True),(True,False)})
        self.assertIsNone(r['interaction_2048'])


if __name__ == '__main__':
    unittest.main()
