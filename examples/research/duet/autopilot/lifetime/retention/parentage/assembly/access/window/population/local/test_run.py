"""Small tori, overlaps, eligibility and exact expectations for the spatial comparison."""
from fractions import Fraction
from itertools import combinations
from unittest import TestCase
from . import run as r


class SpatialTest(TestCase):
    def test_all_wrapped_sites(self):
        for x, bit in enumerate(r.SITES):
            others = r.fam.neighbors(x)
            self.assertEqual(len(others), 4)
            self.assertEqual(r.between(bit, sum(r.SITES[p] for p in others)), 4)
            self.assertEqual(r.between(bit, bit), 0)
        self.assertEqual(r.edges(r.ALL), 2048)
        self.assertEqual(r.between(r.ALL, r.ALL), 2048)

    def test_all_overlaps(self):
        sites = (0, 31, 32, 63, 992, 1023)
        people = {site: i+1 for i, site in enumerate(sites)}
        masks = [sum(r.SITES[x] for i, x in enumerate(sites) if w >> i & 1)
                 for w in range(1 << len(sites))]
        true = [(i, j) for i, j in combinations(sites, 2) if i in r.fam.neighbors(j)]
        for a in masks:
            for b in masks:
                pairs = {(people[i], people[j]) for i, j in true
                         if ((a >> i & 1) and (b >> j & 1)) or ((b >> i & 1) and (a >> j & 1))}
                self.assertEqual(r.between(a, b), len(pairs))
                self.assertEqual(r.enumerate_edges(a, b, people), pairs)

    def test_stages(self):
        people = {i: r.fam.Resident(i, i, site, act, energy, trait, 0)
                  for i, site, act, energy, trait in ((1, 0, 0, 60, -1), (2, 1, 0, 60, 0),
                                                      (3, 32, 0, 60, 1), (4, 31, 0, 59, 0),
                                                      (5, 992, 0, 61, -2))}
        wishes, plans, births, _ = r.fam.settle(people, 6)
        self.assertEqual(len(births), 1)
        stages = r.stages({(1, j) for j in people if j != 1}, 'same', people, wishes, plans,
                          {(1, 2): 6}, {6:'same'})
        self.assertEqual(tuple(stages.values()), (4, 3, 3, 2, 1, 1, 1, 1))

    def test_expectations_and_zeroes(self):
        s = r.Series()
        s.add(2, 4, 3, 3, 4, 1, 0)
        self.assertEqual(s.expectation(), Fraction(1))
        self.assertFalse(s.report()['occupied_sites']['deficit'])
        s.add(3, 5, 2, 256, 1, 0, 0)
        self.assertEqual(s.expectation(), Fraction(6, 5))
        self.assertTrue(s.report()['occupied_sites']['deficit'])
        self.assertFalse(r.Series().report()['anywhere']['tenfold'])
        self.assertEqual(r.summarize([s, s])['totals']['ticks'], 4)
