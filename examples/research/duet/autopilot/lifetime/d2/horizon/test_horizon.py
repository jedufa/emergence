"""A literal short horizon, calendar boundaries and exact expectation checks."""
from fractions import Fraction
from itertools import product
import json
import unittest

from . import run as r

m = r.m


class TestExpectation(unittest.TestCase):
    def setUp(self):
        self.rules = json.loads((r.s.HERE/'selected.json').read_text())
        self.results = json.loads((r.HERE/'results.json').read_text())

    def test_literal_fast(self):
        # Three phases suffice for eight offers, even at duration three.
        rule = self.rules['full']
        net = []
        for x in range(2):
            for a,b in product(range(3,8),repeat=2):
                row = ([x]*a + [1-x]*b + [x]*8)[:8]
                net.append(r.s.play(rule,row)[0])
        self.assertEqual(Fraction(sum(net),len(net)),Fraction(*m.forward('fast',8,rule)))

    def test_constant(self):
        for name in m.LAWS:
            kernel = m.Values(name)
            cells = [[0,0]]*4
            profile = kernel.policy(cells)
            for n in (1,5,28,96):
                self.assertEqual(Fraction(*kernel.value(profile,n,0)),-2*n)
                self.assertEqual(Fraction(*kernel.value(profile,n,96)),-n)

    def test_calendar(self):
        # First loss with a permanent early refusal. Age one includes only
        # the initial offer. Age zero uses the late action even on turn one.
        for age, expected in ((1,140.5),(0,-192)):
            policy = r.policy((age,96,0,0))
            self.assertEqual(Fraction(*m.forward('stationary',96,policy)),expected)

    def test_transfer(self):
        d = self.results['estimates']
        for k in ('24','48','72','96'):
            rows = d[k]
            for name in r.NAMES:
                rule = rows[name]['policy']
                values = [str(Fraction(*m.forward(law,int(k),rule))) for law in m.LAWS]
                self.assertEqual(values,rows[name]['exact_by_regime'])
            self.assertGreaterEqual(rows['age_start']['expected'],rows['age']['expected'])
        self.assertEqual(d['24']['full']['expected'],d['24']['age']['expected'])
        self.assertGreater(d['96']['full']['expected'],d['96']['age']['expected'])
        self.assertLess(d['stationary_0']['full']['expected'],d['stationary_0']['age']['expected'])
        self.assertLess(d['stationary_80']['full']['expected'],d['stationary_80']['age']['expected'])
