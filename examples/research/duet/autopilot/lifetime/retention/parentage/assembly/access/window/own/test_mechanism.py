"""Small independent checks on the closed solution and the row test."""
import unittest
from types import SimpleNamespace
from . import counter as c, mechanism as m


class TestDelay(unittest.TestCase):
    def test_linear_transient(self):
        for size in (-6, -1, 0, 1, 6):
            a = b = z = d = f = 0
            for lag in range(401):
                x = size if not lag else 0
                a, b, z, d, f = x, x-a, x-a-b, b-z-d, -z-d-f
                self.assertEqual(c.linear(lag, size), (a, b, z, d, f, b))

    def test_reflection(self):
        factual = (0, 0, 0, 0, 1023, 0)
        first, error, naive = c.delta(factual, 1060, 8, 1, 0)
        self.assertEqual((first[4], error, naive), (1023, -15, 1038))
        next_state, error, _ = c.delta((0,)*6, 0, 9, 1, error)
        self.assertEqual((next_state[4], error), (-2, 15))

    def test_removal(self):
        rows = [(0, [], [0]*7)]*4 + [(0, [], [-1]+[0]*6)]
        s = SimpleNamespace(action=5, state=(0, 0, 0, 0, 1), base=[100, 0, 0, 0, 0, 5, 0],
                            scores=[4, 0, 0, 0, 0, 5, 0])
        req, suff, delta, _ = m.attribution(rows, s, (0, 0, 0, 0, -3))
        self.assertEqual((req, suff, delta), ((5,), (5,), (192, 0, 0, 0, 0, 0, 0)))

    def test_stop(self):
        trace = [SimpleNamespace(energy=80, state=(0,)),
                 SimpleNamespace(base=[0, 1]+[0]*5, action=1, state=(0,))]
        first, _ = m.replay(trace, [(1, [], [1]+[0]*6)], {1: -1})
        self.assertEqual(first, 2)
        with self.assertRaises(ValueError):
            m.replay(trace, [], {2: 1})
