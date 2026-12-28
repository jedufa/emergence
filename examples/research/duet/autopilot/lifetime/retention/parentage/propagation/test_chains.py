"""Small graph tests including related parents and independent copies."""
import unittest
from . import run as r


class Chains(unittest.TestCase):
    def test_merge_and_split(self):
        # Both grandchildren receive the same side, then pass it to
        # different sides of one child. Count that recipient once.
        family=dict(entry=[[1,'sa','s'],[2,'sb','s']],first_child=3,last=[6],
                    donors=[[2,4],[6,4],[6,2],[8,10]])
        result=r.inspect(family,[57601,57602,57602,57603],{(1,3),(4,6)})
        x=result['events'][0]
        self.assertEqual(x['own'],dict(depth=2,last_birth=57603,transmissions=4,
                                       recipients=3,endpoint=1,nonempty=True))
        self.assertEqual(x['partner']['endpoint'],0)
        self.assertEqual(x['later_family'],[6])
        self.assertEqual(x['later_donation'],[6])
        self.assertEqual(result['matched'],0)

    def test_sibling_controls(self):
        family=dict(entry=[[1,'sa','s'],[2,'sb','s'],[3,'sc','s'],[4,'sd','s']],
                    first_child=5,last=[6,7],donors=[[2,4],[6,8],[10,12]])
        result=r.inspect(family,[57601,57601,57602],{(1,5)})
        self.assertEqual(result['rates']['passed_copy']['difference'],'1/2')
        self.assertEqual(result['control_children'],1)
        with self.assertRaisesRegex(ValueError,'chronology'):
            r.inspect(family,[57601,57601,57601],{(1,5)})


if __name__=='__main__':
    unittest.main()
