"""Falsifiable checks on the ternary search space and the retention path."""
from itertools import product
import json
import unittest

from . import run as r
from . import select as s


class TernaryTests(unittest.TestCase):
    def test_action_family(self):
        values = range(-5,6)
        masks = {sum(int(b+w*x+h*y > 0) << (3*y+1+x)
                     for y in range(2) for x in (-1,0,1))
                 for b,w,h in product(values, repeat=3)}
        self.assertEqual(masks,{a for a in range(64) if s.legal(a,0)[2]})
        self.assertEqual(sum(map(s.monotone,range(64))),36)

    def test_classes(self):
        for t in range(4096):
            row = [(t >> (2*i)) & 3 for i in range(6)]
            flags = s.legal(12,t)
            self.assertEqual(flags[3],row[:3] == row[3:])
            self.assertEqual(flags[4],set(row) <= {0,3})
            self.assertEqual(flags[5],len(set(row[:3])) == len(set(row[3:])) == 1)

    def test_all_lifts(self):
        seen = set()
        for code in range(4096):
            extended = r.lift(code)
            seen.add(extended)
            a,t = divmod(code,256)
            b,u = divmod(extended,4096)
            for i,j in enumerate((0,2,3,5)):
                self.assertEqual((a >> i) & 1,(b >> j) & 1)
                self.assertEqual((t >> (2*i)) & 3,(u >> (2*j)) & 3)
        self.assertEqual(len(seen),4096)

    def test_prefix_coverage(self):
        for row in s.cases(False,0):
            for i in (0,24,48):
                self.assertEqual({x//2 for x in row[i:i+12]}, {0,2})

    def test_survival_of_state(self):
        result = json.loads((s.HERE/'results.json').read_text())
        self.assertTrue(all(r.preserves(4096*a+t) for a,t in result['full_optima']))
        self.assertEqual(result['strict']['from_binary'],[[12,1168,1440],[12,1424,1981]])
        for item in result['transfer'].values():
            for field in ('net','correct','post'):
                self.assertEqual(item['one_step'][field],item['reset'][field])

    def test_noisy_input_can_defeat_retention(self):
        # A gather success followed by a contradictory gather failure.
        self.assertEqual(s.play(12,1424,[5,4,2,2,1])['post'],1)
        self.assertEqual(s.play(12,1424,[5,4,2,2,1],True)['post'],0)
        self.assertEqual(s.play(12,1424,[5,4,2,2,0])['post'],0)
        self.assertEqual(s.play(12,1424,[5,4,2,2,0],True)['post'],1)


if __name__ == '__main__':
    unittest.main()
