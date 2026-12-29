"""Reconcile statements about advantage and delay with the proof outputs."""
import unittest
from . import verify as v


class Findings(unittest.TestCase):
    def test_signed_comparison(self):
        full=v.v.read(v.HERE.parent/'comparisons.json')['counts']
        cuts=[v.v.read(v.HERE/f'cut{n}.json')['combined'] for n in (2048,792)]
        groups=v.v.read(v.HERE/'pilot.json')['groups']
        order=[full,*cuts,groups['all']['counts']]
        self.assertEqual([x['robust_C_minus_F'] for x in order],
                         [[-8,84],[-4,77],[1,72],[2,72]])
        self.assertEqual(groups['after38']['counts']['robust_C_minus_F'],[0,70])
        self.assertEqual(groups['after38']['majority_copy'],'yes')
        for left,right in zip(order,order[1:]):
            for measure,(a,b) in left.items():
                lo,hi=right[measure]
                self.assertTrue(a<=lo<=hi<=b)

    def test_disjoint_duration(self):
        blocks=v.v.read(v.HERE/'cut792.json')['blocks']
        expanded=v.v.read(v.HERE.parent/'expanded.json')
        for rule in 'BCF':
            parts=[q['duration']['intact'][rule] for q in blocks.values()]
            for field in ('ticks','left_only_survivors','right_only_survivors'):
                x=expanded['within_growth'][rule+'-L'+rule]
                self.assertEqual(sum(r[field] for r in parts),x[field])
            self.assertTrue(all(r['ticks']>0 for r in parts))
        early=blocks['0_792']['duration']
        self.assertEqual(early['entrants']['F'],159)
        z=early['intact']['F']
        self.assertEqual((z['left_only_survivors'],z['right_only_survivors']),(8,0))
        data=v.v.verify()
        c,_=v.collect(data,792)
        self.assertEqual(c.alive[v.t.RULES['LF']],0)
        self.assertEqual(c.alive[v.t.RULES['F']],8)
        self.assertEqual({p['challenge_ticks'] for p,r in data.values() if p['founders']==792},
                         {14400})
        lower=early['work']['F']-early['work']['LF']-8*14399
        self.assertEqual(lower,12535)
        self.assertEqual(z['joint_failure_ticks_bounds'][0],lower)
        self.assertEqual(-(-lower//151),84)


if __name__=='__main__':
    unittest.main()
