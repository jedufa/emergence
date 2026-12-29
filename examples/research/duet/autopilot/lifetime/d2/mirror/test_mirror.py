"""Mechanism checks requiring no C++ build or long propagation."""
from collections import Counter
from itertools import product
import json
import unittest

from . import run as r


def table(w):
    return divmod(r.c.compile_table(w)[0],4096)


class MirrorTests(unittest.TestCase):
    def test_domain(self):
        # Four gain-after-rest entries per valid table are unconstrained.
        counts = Counter(r.identify(a,t) for a,t in product(range(64),range(4096)))
        self.assertEqual(counts.pop(None), 2**18-8*16)
        self.assertEqual(counts, {tag:16 for tag in r.GROUPS})

    def test_cells(self):
        for d in (-1,1):
            a,t = table((0,0,0,d, 0,0,0,0,0,0,d))
            tag = (-d,'keep')
            self.assertEqual(r.identify(a,t), tag)
            for cell in range(6):
                self.assertIsNone(r.identify(a^(1<<cell), t))
                for gain in (0,1):
                    changed = r.identify(a,t^(1<<(2*cell+gain)))
                    if gain and not (a >> cell & 1):
                        self.assertEqual(changed,tag)
                    elif cell in (1,4):
                        self.assertEqual(changed,(-d,'force_plus' if cell==1 else 'force_minus'))
                    else:
                        self.assertIsNone(changed)
            self.assertEqual(r.identify(a,t^(1<<2)^(1<<8)),(-d,'toggle'))

    def test_two_moves(self):
        train = list(r.s.cases())
        def evaluate(w):
            a,t = table(w)
            return sum(r.s.play(a,t,row)['net'] for row in train)
        zero = (0,)*11
        blank = evaluate(zero)
        hits = []
        for j,d in product(range(11),(-1,1)):
            u = list(zero)
            u[j] = d
            if evaluate(u)<blank:
                continue
            for k,e in product(range(11),(-1,1)):
                v = u.copy()
                v[k] += e
                if abs(v[k])<=1 and r.identify(*table(v)) is not None:
                    self.assertGreater(evaluate(v),evaluate(u))
                    hits.append((j,d,k,e))
        self.assertCountEqual(hits,[(10,-1,3,-1),(10,1,3,1)])

    def test_even_gap_alias(self):
        by = {(e['initial'],e['blank']):e
              for e in json.loads((r.HERE/'results.json').read_text())['groups']}
        for tag,group in by.items():
            self.assertEqual(r.ledger(tag,r.s.cases()),group['train'])
            for gap in (1,12):
                self.assertEqual(r.ledger(tag,r.s.cases(False,gap)),group[f'gap{gap}'])
        for sign in (-1,1):
            keep,toggle = by[sign,'keep'],by[sign,'toggle']
            self.assertEqual(keep['gap12'],toggle['gap12'])
            self.assertLess(toggle['gap1']['net'],keep['gap1']['net'])
        plus,minus = by[1,'keep'],by[-1,'keep']
        self.assertGreater(plus['train']['net'],minus['train']['net'])
        self.assertLess(plus['gap12']['net'],minus['gap12']['net'])


if __name__ == '__main__':
    unittest.main()
