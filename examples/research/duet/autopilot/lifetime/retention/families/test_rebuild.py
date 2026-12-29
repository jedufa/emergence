"""Interventions and complete reconstruction of the delayed response."""
import unittest
from . import rebuild as b


class Checks(unittest.TestCase):
    def test_padding(self):
        a = [(1,[],[1]*7)]
        c = [(-1,[(0,-1)],[-1]*7), (0,[(0,1)],[3]*7)]
        self.assertEqual(b.recombine(a,c),[(1,[],[-1]*7),(0,[],[3]*7)])
        self.assertEqual(b.recombine(c,a),[(-1,[(0,-1)],[1]*7),(0,[(0,1)],[0]*7)])
        self.assertEqual(b.recombine(c,c),c)
        self.assertEqual(b.recombine([],[]),[])

    def test_no_response(self):
        trace = [(5,30,[0]*5+[100,0])]*87
        result = b.replay([],trace)
        self.assertFalse(result['joint'])
        self.assertTrue(result['ordinary'])
        self.assertEqual(result['first_between'],0)

    def test_family(self):
        b.verify()
