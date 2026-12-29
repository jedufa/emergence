"""Exact reachable cells and conditions for the paired count."""
from unittest import TestCase

from . import check as c


class Costs(TestCase):
    def test_preference_and_truth(self):
        binary = c.read(c.b.HERE,'selected.json')['full']
        # In state zero on a negative cue, rest yields no gain either way.
        correct = []
        for paying_cue in (0,1):
            gather = binary['A'] & 1
            delta = -1-gather+gather*(6 if paying_cue == 0 else -6)
            _, new = c.cell(binary,2,0,0,int(delta > 0))
            self.assertEqual((gather,delta,new), (0,-1,0))
            correct.append((1-new) == paying_cue)
        self.assertEqual(correct, [False,True])

    def test_phase_conditions(self):
        left = [0,5]*6+[0]*3+[5]*9
        self.assertEqual(c.phase(left,[x^1 for x in left]),3)
        for bad in ([0]*12+left[12:],left[:12]+[0]*12,left[:16]+[4]*8):
            with self.assertRaises(ValueError):
                c.phase(bad,[x^1 for x in bad])

    def test_counts(self):
        result = c.report()
        self.assertEqual(result['by_position'], [384,204,107,48,19,9,5,1,0,0,0,0])
        self.assertEqual((result['missed_good'],result['extra_bad']), (393,384))
        self.assertEqual((result['additional_correct'],result['advantage']), (777,4653))
