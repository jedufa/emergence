"""Routing equivalence, pairing, missing outcome and address interventions."""
import json
import unittest
from . import run as r

s = r.s


class TestRouting(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((s.HERE/'selected.json').read_text())
        self.choice = self.data['by_route'][self.data['chosen']]

    def test_coverage(self):
        self.assertEqual((2+4)**8 * 8, 13436928)
        self.assertEqual((2*2+4)**8,2**24)
        for key in ('train', *s.REGIMES):
            group = iter(s.schedules(key))
            left, first, second, right = [next(group) for _ in range(4)]
            for a,b,c,d in zip(left,first,second,right,strict=True):
                x,g,ctx,p = a
                self.assertEqual(b,(x,g^(ctx==0),ctx,p))
                self.assertEqual(c,(x,g^(ctx==1),ctx,p))
                self.assertEqual(d,(x,1-g,ctx,p))

    def test_unavailable_outcomes(self):
        a,t = self.choice['A'],self.choice['T']
        for i in range(8):
            take = (a >> i) & 1
            self.assertEqual(take,(i//4)==(i%2))
            self.assertEqual(t >> (2*i) & 1,(i//4)^take)
            self.assertEqual(t >> (2*i+1) & 1,i//4 if take else 0)

    def test_first_response(self):
        # The first choice cannot be changed by this offer's hidden quality.
        for x in range(4):
            rows = [[(x,good,x//2,0)] for good in (0,1)]
            self.assertEqual(*[r.simulate(self.choice,row)[1] for row in rows])

    def test_matched_rule(self):
        data = json.loads((s.HERE/'results.json').read_text())
        for item in data.values():
            self.assertEqual(item['hand']['action_differences'],0)
            self.assertEqual(item['sham']['action_differences'],0)
        block = data['blocks']
        self.assertEqual(block['full']['stable'], 3072)
        self.assertEqual(block['erase']['stable_hits'],1536)
        self.assertEqual(block['full']['stable_hits'],3072)
        self.assertGreater(block['collapsed']['phase1'],block['full']['phase1'])
        self.assertLess(data['parity']['full']['net'],data['parity']['collapsed']['net'])


if __name__ == '__main__':
    unittest.main()
