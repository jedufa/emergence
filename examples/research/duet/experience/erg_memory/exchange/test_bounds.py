"""Small integer tables, exact checks and deliberately invalid certificates."""
from copy import deepcopy
from itertools import combinations_with_replacement
import random
import unittest

if __package__:
    from . import bounds as b
    from . import search
else:
    import bounds as b
    import search


def stats(masks):
    return tuple(sum(b.COLUMNS[i][j] for i in masks) for j in range(22))


class Bounds(unittest.TestCase):
    def test_definitions(self):
        for i,z in enumerate(b.EVENTS):
            a,c = i&7,i>>3
            self.assertEqual(z['single_rule'], (a|c).bit_count()==1)
            self.assertEqual(z['common_rule'], bool(a&c))
            self.assertEqual(z['unchanged_split'], a==c and 0<a<7)
            self.assertEqual(z['changed'], a!=c)
            self.assertEqual(z['any_success'],z['one_law']+z['common_rule']+
                             z['both_laws_without_common'])
            self.assertEqual(z['one_law'],z['ordinary_only']+z['exchange_only'])
            self.assertEqual(sum(v for k,v in z.items() if k.startswith('reversal_')),
                             (a&~c).bit_count()*(c&~a).bit_count())

    def test_arithmetic(self):
        proof = dict(weights=[0,1]+[0]*20,scale=1,witness=[1]*64)
        self.assertEqual(b.endpoint(proof,stats(range(64)),b.OBJECTIVES['any_success'],1),
                         (32,63))
        for name,value in [('weights',[1]+[0]*21), ('weights',[0]*21),
                           ('scale',0),('scale',True), ('witness',[0]*64),
                           ('witness',[1.]*64),('witness',[-1]*64)]:
            with self.assertRaises(ValueError):
                b.endpoint({**proof,name:value},stats(range(64)),b.OBJECTIVES['any_success'],1)

    def test_saved(self):
        if not (b.HERE/'certificates.json').exists():
            self.skipTest('pending all fifteen comparisons')
        x = b.json.loads((b.HERE/'certificates.json').read_bytes())
        m = b.observed(b.s.load(b.s.a.v.verify()))
        self.assertEqual(list(m),x['margins'])
        b.verify(x['certificates'],m)
        y = deepcopy(x['certificates'])
        y.pop('common_rule')
        with self.assertRaises(ValueError):
            b.verify(y,m)

    def test_optional_search(self):
        try:
            import scipy.optimize
        except ImportError:
            self.skipTest('optional SciPy search')
        # All margins are equal for odd and even parity on the first three bits.
        odd = stats([1,2,4,7])
        even = stats([0,3,5,6])
        self.assertEqual(odd,even)
        possible = {k:set() for k in b.OBJECTIVES}
        for masks in combinations_with_replacement(range(8),4):
            if stats(masks)==odd:
                for k,values in b.OBJECTIVES.items():
                    possible[k].add(sum(values[j] for j in masks))
        results = b.verify(search.solve(odd),odd)
        for k,r in results.items():
            self.assertEqual(r['bounds'], [min(possible[k]), max(possible[k])])
            self.assertTrue(r['sharp'])
        rng = random.Random(1048)
        for n in (30,63,512):
            masks = [rng.randrange(64) for _ in range(n)]
            data = stats(masks)
            for k,record in b.verify(search.solve(data),data).items():
                actual = sum(b.OBJECTIVES[k][j] for j in masks)
                self.assertLessEqual(record['bounds'][0],actual)
                self.assertGreaterEqual(record['bounds'][1],actual)


if __name__ == '__main__':
    unittest.main()
