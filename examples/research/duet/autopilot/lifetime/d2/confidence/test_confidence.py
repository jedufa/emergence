"""Small independent checks on the response and exact forward calculations."""
from fractions import Fraction
from itertools import product
import json
import unittest

from . import model as m, run


class Preferences(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.picks = json.loads((run.HERE / 'selected.json').read_text())
        cls.results = json.loads((run.HERE / 'results.json').read_text())

    def test_explicit_lifetimes(self):
        for table in self.picks.values():
            total = events = 0
            for values in product((-1, 1), repeat=7):
                target, *row = values
                w = 1
                multiplicity = 1
                energy = 0
                for cue, noise in zip(row[::2], row[1::2]):
                    multiplicity *= 3 if noise == 1 else 1
                    energy -= 1
                    if w * cue > 0:
                        good = target * noise == cue
                        energy += 5 if good else -7
                        w = cue * table[2 * (abs(w) - 1) + int(good)]
                    target *= -1
                events += multiplicity
                total += energy * multiplicity
            self.assertEqual(events, 2 * 8**3)
            self.assertEqual(Fraction(total, events), m.evaluate(m.signed(table), 1, 4, 1)[0])
            self.assertEqual((total, events), m.signed_total(table, 1, 4, 1))

    def test_exact_reduction(self):
        for table in product(m.choices(2), repeat=4):
            self.assertEqual(Fraction(*m.signed_total(table, 2, 3, 1)),
                             m.evaluate(m.signed(table), 2, 3, 1)[0])

    def test_counter_and_collapse(self):
        self.assertEqual(list(m.counter(2)), self.picks['k2'])
        self.assertNotEqual(list(m.counter(3)), self.picks['k3'])
        for table in self.picks.values():
            self.assertEqual(m.evaluate(m.signed(m.collapse(table))),
                             m.evaluate(m.signed(self.picks['k1'])))

    def test_initial_preference_symmetry(self):
        # Reversing the initial preference
        # can permute paths without altering unconditional energy.
        for table in self.picks.values():
            _, act, write = m.signed(table)
            self.assertEqual(m.evaluate((1, act, write)), m.evaluate((-1, act, write)))
            self.assertEqual(m.evaluate((1, act, write), 32, 2, 1)[0], -144)

    def test_binary_optimum(self):
        code = self.results['training']['binary']['code']
        self.assertEqual(m.evaluate(m.binary(code)), m.evaluate(m.signed(self.picks['k1'])))
        self.assertEqual(m.evaluate(m.binary(0))[0], -96)
        self.assertEqual(m.evaluate(m.binary(4095))[0], -192)

    def test_report_and_controls(self):
        self.assertEqual(self.results, run.report(self.picks, self.results['training']))
        for key, row in self.results['training'].items():
            if key != 'binary':
                self.assertEqual(Fraction(row['exact']), Fraction(*m.signed_total(self.picks[key])))
        for d, f in ((8, -1), (8, 9), (0, 0)):
            with self.assertRaises(ValueError):
                m.evaluate(m.binary(0), 2, d, f)
