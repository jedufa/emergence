"""Independent finite outcome spaces for the hypothetical paired sign design."""
import argparse
from collections import Counter
from fractions import Fraction
import itertools
import math
import unittest

from tools.assist import power


class Power(unittest.TestCase):
    def test_exact_boundaries(self):
        for family in (1, 2, 6, 32, 99):
            for d, k in enumerate(power.cutoffs(128, family)):
                rank = sum(math.comb(d, j) for j in range(k+1))
                self.assertLess(Fraction(2*family*rank, 2**d), Fraction(1, 20))
                self.assertGreaterEqual(Fraction(2*family*(rank+math.comb(d, k+1)), 2**d), Fraction(1, 20))

    def test_exhaustive_zero_negative_positive(self):
        # Enumerate every 10-origin sign history. P(tie, loss, win) = (4,1,3)/8.
        n = 10
        weights = Counter()
        for history in itertools.product((0, -1, 1), repeat=n):
            d, wins = n-history.count(0), history.count(1)
            weights[d,wins] += 4**(n-d)*3**wins
        for family, positive in itertools.product((1, 6), (False, True)):
            totals, rejected = Counter(), Counter()
            for (d, wins), weight in weights.items():
                # Count equally likely sign strings at least as extreme under the null.
                tail = sum(abs(2*i.bit_count()-d) >= abs(2*wins-d) for i in range(2**d))
                totals[d] += weight
                if Fraction(family*tail, 2**d) < Fraction(1,20) and (not positive or 2*wins > d):
                    rejected[d] += weight
            result = power.sensitivity([n], .5, .75, family, positive, range(n+1))
            for row in result["conditional"]:
                d = row["non_ties"]
                self.assertAlmostEqual(row["conditional_power"], rejected[d]/totals[d], places=14)
            self.assertAlmostEqual(result["grid"][0]["unconditional_power"], sum(rejected.values())/8**n, places=14)

    def test_documented_grid_and_fixed_exposure(self):
        parser = argparse.ArgumentParser()
        power.register(parser.add_subparsers(required=True))
        args = parser.parse_args("power --assigned 96 192 384 768 --non-tie-rate .1 "
                                 "--positive-share .75 --predicted-positive --given 7 8 10".split())
        result = args.handler(args)
        self.assertEqual(result["minimum_non_ties"], 8)
        self.assertEqual(result["first_grid_at_target"], 768)
        self.assertEqual([r["minimum_positive"] for r in result["conditional"]], [None, 8, 10])
        self.assertAlmostEqual(result["conditional"][2]["conditional_power"], .75**10, places=14)
        # Reference probabilities from integer multinomial counts with weights
        # (36, 1, 3) for tie, loss, win and denominator 40**N.
        expected = [.07349665437014367, .2659988641111835, .6519589311998761, .9624954139869644]
        for row, value in zip(result["grid"], expected, strict=True):
            self.assertAlmostEqual(row["unconditional_power"], value, places=12)
            self.assertLessEqual(value, row["probability_enough_non_ties"])

    def test_direction_ties_and_discreteness(self):
        for q, p, positive, expected in ((0, 1, True, 0), (1, 0, False, 1),
                                          (1, 0, True, 0), (1, 1, True, 1)):
            result = power.sensitivity([7, 8], q, p, predicted_positive=positive)
            self.assertEqual([r["unconditional_power"] for r in result["grid"]], [0, expected])
        rows = power.sensitivity([8, 9], 1, .75, predicted_positive=True)["grid"]
        self.assertGreater(rows[0]["unconditional_power"], rows[1]["unconditional_power"])
        self.assertIsNone(power.sensitivity([96], 0, 1)["first_grid_at_target"])

    def test_numerical_tails(self):
        tiny = power.sensitivity([8], 1, 1e-20, predicted_positive=True)
        self.assertTrue(math.isclose(tiny["grid"][0]["unconditional_power"], 1e-160, rel_tol=1e-12))
        n = 32768
        result = power.sensitivity([n], 1, .5)
        k = n-result["conditional"][0]["minimum_positive"]
        weight = tail = 1
        for j in range(1, k+1):
            weight = weight*(n-j+1)//j
            tail += weight
        self.assertAlmostEqual(result["grid"][0]["unconditional_power"], 2*tail/2**n, places=10)
        self.assertLess(2*tail/2**n, .05/6)
        # P(enough) when all positive also checks the large-N non-tie count distribution.
        r = power.sensitivity([4096], 0.5, 1)["grid"][0]
        self.assertEqual(r["probability_enough_non_ties"], 1)
        self.assertEqual(r["unconditional_power"], 1)

    def test_invalid_inputs(self):
        for changes in (dict(assigned=[]), dict(assigned=[32769]), dict(assigned=[False]),
                        dict(non_tie_rate=-.01), dict(non_tie_rate=math.nan), dict(positive_share=1.1),
                        dict(positive_share=math.inf), dict(given=[-1]), dict(given=[97]),
                        dict(family=0), dict(family=True), dict(predicted_positive=1)):
            options = dict(assigned=[96], non_tie_rate=.25, positive_share=.6)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                power.sensitivity(**{**options, **changes})
