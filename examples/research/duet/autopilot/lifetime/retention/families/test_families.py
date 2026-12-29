"""Small checks of family denominators, timing, strictness and pair symmetry."""
import unittest
from . import run as f


class FamilyTests(unittest.TestCase):
    def test_strict_at_target(self):
        def joint(*out):
            return f.classify(out, 12, (5,0), False)
        self.assertTrue(joint(0,12,5,0,1,1)['joint'])
        self.assertFalse(joint(0,11,5,0,1,1)['response'])
        self.assertFalse(joint(0,12,0,5,1,1)['response'])
        for margins in [(0,1),(1,0)]:
            self.assertFalse(joint(0,12,5,0,*margins)['response'])
        self.assertTrue(joint(4,12,5,0,1,1)['response'])
        self.assertFalse(joint(4,12,5,0,1,1)['joint'])

    def test_multiplicity(self):
        records = {1:'v',2:'w',3:'w',4:'w'}
        match = f.pool([1,2,3], records, lambda k:dict.fromkeys(f.TESTS,k=='w'))
        self.assertEqual(match['individuals']['joint'],2)
        self.assertEqual(match['pairs']['joint'],1)
        self.assertEqual(match['pairs']['total'],2)
        self.assertEqual(match['individuals']['total'],3)

    def test_single_row_pulse(self):
        # A positive reading raises action one, zero leaves the default at zero.
        key = ('s4334333333','s3333333333')
        self.assertEqual(f.r.decode(key)[0][0],1)
        trace = [(0,8,[20,0,0,0,0,0,0]), (1,12,[20,20,0,0,0,0,0])]
        # The constructed pulse test also exercises a zero reading and ties.
        for pair in (key, key[::-1]):
            self.assertEqual(f.sparse(pair,trace,1), f.dense(key,trace,1))
            self.assertEqual(f.sparse(pair,trace,1)[-1],0)

    def test_records(self):
        f.verify()
