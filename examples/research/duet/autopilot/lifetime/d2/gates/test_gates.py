"""Check tie handling, observability and single edits independently."""
from itertools import product
import json
import unittest
from . import run as r

c = r.c


class GateTests(unittest.TestCase):
    def test_domain(self):
        for u in (0,1,7,93,1234,c.ORIGIN,c.ALL-1):
            w = c.decode(u)
            self.assertEqual(c.encode(w),u)
            moves = {c.encode((*w[:j],w[j]+d,*w[j+1:]))
                     for j,d in product(range(11),(-1,1)) if -1<=w[j]+d<=1}
            self.assertEqual(moves,set(r.neighbors(u)))
        self.assertEqual(len(set(r.neighbors(c.ORIGIN))),22)

    def test_minimal_and_strict(self):
        # The second, post hoc control uses coefficients outside the ternary search.
        simple = (0,0,0,-1,0,0,0,0,0,0,-1)
        strict = (-1,0,0,-2,0,1,0,0,0,0,-2)
        winner = json.loads((r.s.HERE/'selected.json').read_text())['full']
        for w in (simple,strict):
            code,ma,mu = c.compile_table(w)
            a,t = divmod(code,4096)
            self.assertEqual(a,winner['A'])
            self.assertEqual((ma,mu), (1,1) if w==strict else (0,0))
            for i,(h,x) in enumerate(c.CELLS):
                take = a >> i & 1
                self.assertEqual(take, h*x < 0)
                for gain in range(1+take):
                    idx = 2*i+gain
                    self.assertEqual(t >> idx & 1, winner['T'] >> idx & 1)
                    self.assertEqual(t >> idx & 1, (h>0) ^ (take and not gain))

    def test_neutral_route(self):
        path = json.loads((c.HERE/'results.json').read_text())['neutral_route']
        self.assertEqual(path[0][0],[0]*11)
        for u,z in path:
            a,t = divmod(c.compile_table(u)[0],4096)
            self.assertEqual(sum(r.s.play(a,t,row)['net'] for row in r.s.cases()),z)
        for (u,n),(v,m) in zip(path,path[1:]):
            self.assertEqual(sum(abs(x-y) for x,y in zip(u,v,strict=True)),1)
            self.assertLessEqual(n,m)

    def test_absence_of_direct_gain(self):
        # A first action-only innovation without memory is costly on a
        # counterbalanced schedule. Updates alone leave the motor all-rest.
        train = list(r.s.cases())
        blank = -sum(map(len,train))
        for u in r.neighbors(c.ORIGIN):
            a,t = divmod(c.compile_table(c.decode(u))[0],4096)
            self.assertLessEqual(sum(r.s.play(a,t,row)['net'] for row in train),blank)


if __name__ == '__main__':
    unittest.main()
