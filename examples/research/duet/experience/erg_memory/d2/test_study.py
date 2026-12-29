"""Paired duration identities independent of GPU availability."""
import unittest
from . import study as s


class StudyTests(unittest.TestCase):
    def test_triangle(self):
        true = dict(zip((s.keys[k] for k in s.NAMES), (23,31,45,21,32,8)))
        inputs = {pair:sum(true[x] for x in pair) for pair in s.PAIRS}
        self.assertEqual(s.triangle(inputs), true)
        inputs[s.PAIRS[0]] += 1
        with self.assertRaises((ValueError, AssertionError)):
            s.triangle(inputs)
        inputs[s.PAIRS[0]] -= 1
        inputs[s.PAIRS[-1]] = 0
        with self.assertRaises((ValueError, AssertionError)):
            s.triangle(inputs)

    def test_pairs(self):
        # Paired failures exclude pre-challenge losses. A one-sided winner
        # can account for no more than CAP ticks of the total advantage.
        c = s.t.a.Cohort(12)
        c.entry = dict.fromkeys(range(3), 9)
        z = {}
        for a,b in s.PAIRS[-3:]:
            c.alive.update({a:4,b:3})
            c.shared[frozenset((a,b))] = 2
            z[a],z[b] = 78000+s.CAP*2+9,78000
        out = s.account(c,z)
        for row in out['modes'].values():
            self.assertEqual(row['failed_both'], 4)
            self.assertEqual(row['joint_failure_ticks_bounds'], [9,3*s.CAP+9])
        self.assertIsNone(s.account(c,{})['modes']['F']['ticks'])

    def test_impossible_triple(self):
        c = s.t.a.Cohort(2)
        for a,b in s.PAIRS[:3]:
            c.alive.update({a:1,b:1})
            c.shared[frozenset((a,b))] = 0
            self.assertEqual(c.pair(a,b)['neither'], 0)
        with self.assertRaisesRegex(ValueError, 'infeasible growth table'):
            s.ordinary_joint(c)

    def test_assignment(self):
        plans = s.d.plans()
        self.assertEqual(len(plans), 18)
        self.assertEqual(sum(p['founders']*2 for p in plans.values()), 135168)
        self.assertEqual(len({s.v.native_digest(p) for p in plans.values()}), len(plans))
        for name,p in plans.items():
            self.assertEqual(p, s.v.read(s.d.HERE/'plans'/(name+'.json')))

    def test_first_prefix(self):
        c,z = s.prefix(s.v.verify(s.d.HERE),1024)
        self.assertEqual(len(z),6)
        self.assertEqual(c.size,1024)
        self.assertEqual([x['ticks'] for x in s.account(c,z)['modes'].values()],
                         [141147,341299,168493])


if __name__ == '__main__':
    unittest.main()
