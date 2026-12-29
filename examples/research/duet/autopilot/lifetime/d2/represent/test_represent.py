"""Independent closed forms, signed strand layout and negative controls."""
from dataclasses import replace
from itertools import product
import json
import unittest

from . import run as r


def follow(net, values):
    state = (0,) * len(net.rows)
    for x in values:
        state = net.step(state, x)
        yield state


class Construction(unittest.TestCase):
    def test_strands(self):
        left, right = r.ORDER.strands()
        self.assertEqual((len(left), right, sum(map(abs, left))), (90, (), 34))
        self.assertEqual([left[i*(i+9)+9+2*i] for i in range(6)], [-1,1,-1,-1,0,0])
        for bad in [replace(r.ORDER, vote=(4,)*6), replace(r.ORDER, rows=((1,2),)+r.ORDER.rows[1:])]:
            with self.assertRaises(ValueError):
                bad.strands()

    def test_short(self):
        for c, h, x in product((-1,1), repeat=3):
            values = 48, 48+24*c, 48+36*h, 48+24*x
            last = list(follow(r.SHORT, values))[-1]
            self.assertEqual(last[3:], (24*x+36*h-24*c, 24*x-36*h+24*c, -24*x+36*h+24*c))
            self.assertGreater(r.SHORT.signed(last)*c*h*x, 0)
            self.assertEqual(list(follow(r.SHORT, (13,1023,*values)))[-1], last)

    def test_order_formula(self):
        for gap, s, h, q in product((6,7), (-1,1), (-1,1), (-1,1)):
            values = (48-24*s,48+24*s,48+36*h,48,48+24*s,48-24*s,48-36*h,
                      *((48,)*gap),48-24*q,48+24*q)
            trace = list(follow(r.ORDER, values))
            self.assertLess(max(abs(v) for row in trace for v in row), 1023)
            z = 96*s-72*h
            a, b, c, d, e, f = trace[-1]
            self.assertGreater(b, 0)
            if gap == 7:
                self.assertEqual((a,c,d), (48*q,48*q+z,48*q-z))
                self.assertLess(e*f, 0)
                self.assertEqual(r.ORDER.signed(trace[-1]), 1+2*s*h*q)
            else:
                self.assertEqual((a,e,f), (48+48*q,-24*q+z,-24*q-z))
                self.assertLess(c*d, 0)
                self.assertEqual(r.ORDER.signed(trace[-1]), s*h*q)

    def test_receipt(self):
        doc = r.evaluate()
        self.assertEqual(doc, json.loads((r.HERE/'results.json').read_bytes()))
        self.assertEqual(doc['sensitivity']['feedback_13_83'], [4,8])
        self.assertEqual(doc['sensitivity']['gaps_0_to_45'], [7]*3+[8]*30+[7]*2+[5]*11)
