"""Brute-force the two counting identities for small parent groups."""
from itertools import product, combinations
import unittest

from . import encounters as e


def summary(people):
    return sum(i & 1 for i in people), sum(i >> 1 for i in people), people.count(3)


def compatible(a, b):
    return bool((a & 1 and b & 2) or (a & 2 and b & 1))


class Encounter(unittest.TestCase):
    def test_intersection(self):
        for people in product(range(4), repeat=5):
            direct = sum(compatible(a, b) for a, b in combinations(people, 2))
            self.assertEqual(e.possible(*summary(people)), direct)

    def test_two_sides(self):
        for people in product(range(4), repeat=6):
            left, right = people[:3], people[3:]
            direct = sum(compatible(a, b) for a, b in product(left, right))
            self.assertEqual(e.side(*summary(left), *summary(right)), direct)

    def test_weights(self):
        row = e.Totals()
        for value in (1, 2, 3):
            row.add((2, 0, [(1, value)]*3, 0))
        self.assertEqual(row.baseline(2), e.Fraction(11, 6))
        self.assertTrue(row.report()['sides']['tenfold'])
