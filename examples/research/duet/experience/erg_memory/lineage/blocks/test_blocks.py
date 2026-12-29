import unittest
from . import verify as v


class Blocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=v.v.verify()

    def test_design(self):
        for size,panels,arms in [(792,7,41),(2048,9,43)]:
            z=v.design(self.data,size)
            self.assertEqual((z['panels'],z['pairs'],z['rank'],z['arms']),(panels,34,13,arms))

    def test_combination(self):
        def bound(lo,hi):
            return {'x':dict(bounds=[lo,hi],attained=[lo,hi])}
        x,y=bound(2,5),bound(-1,4)
        z=v.combine([x,y],bound(0,10))
        self.assertEqual(z['x']['bounds'],[1,9])
        self.assertTrue(z['x']['sharp'])
        with self.assertRaisesRegex(ValueError,'incompatible bounds'):
            v.combine([x,y],bound(2,10))

    def test_entry(self):
        from . import entry
        result=entry.evaluate(self.data)
        self.assertEqual(result,v.v.read(v.HERE/'entry.json'))
        self.assertEqual(result['6144']['upper_union'],335)
        self.assertEqual(entry.feasibility(10,4,[4,5,6]),
                         dict(all_enter_slack=0,only_required_slack=0))
        self.assertLess(entry.feasibility(10,4,[3,5,6])['all_enter_slack'],0)
        self.assertLess(entry.feasibility(10,4,[4,5,7])['only_required_slack'],0)

    def test_pilot(self):
        from . import pilot
        c,fixed=pilot.pilot(self.data)
        self.assertEqual(len(v.b.observed(c)),56)
        self.assertEqual(fixed['robust_C']['bounds'],[2,2])
        self.assertEqual(fixed['any_success']['bounds'],[3,3])
        path=v.HERE/'pilot.json'
        if path.exists():
            self.assertEqual(pilot.evaluate(self.data),v.v.read(path))

    def test_saved(self):
        checked=0
        for n in v.SIZES:
            path=v.HERE/f'cut{n}.json'
            if path.exists():
                self.assertEqual(v.evaluate(self.data,n),v.v.read(path))
                checked+=1
        if not checked:
            self.skipTest('no complete partition yet')


if __name__=='__main__':
    unittest.main()
