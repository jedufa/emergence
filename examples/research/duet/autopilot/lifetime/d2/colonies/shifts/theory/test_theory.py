"""Small exact checks. No external simulator, device, scientific data or network."""
from fractions import Fraction as F
import json
from pathlib import Path
import unittest

from . import edges, exact, parity, proof, rates, report, rules

HERE = Path(__file__).resolve().parent


class Observable(unittest.TestCase):
    def test_blind_rest_and_first_meal(self):
        for gain in (False, True):
            obs = rules.Belief()
            obs.before(-1)
            obs.observe(-1, False, False)
            self.assertEqual(len(obs.mass), 4)
            obs.before(-1)
            obs.observe(-1, True, gain)
            self.assertEqual(obs.paying(-1), int(gain))
            self.assertEqual(obs.reversing(), F(1,2))
            with self.assertRaises(ValueError):
                obs.observe(-1, False, True)
            with self.assertRaises(ValueError):
                obs.observe(-1, True, not gain)

    def test_repeated_blanks_are_one_gap(self):
        for gap in (1, 2, 17):
            obs = rules.Belief()
            obs.before(-1)
            obs.observe(-1, True, True)
            for _ in range(gap):
                obs.before(0)
                obs.observe(0, False, False)
            obs.before(1)
            self.assertEqual(obs.paying(1), F(1,2))
            obs.observe(1, True, True)
            self.assertEqual(obs.reversing(), 1)
            obs.before(0)
            obs.before(-1)
            self.assertEqual(obs.paying(-1), 1)

    def test_same_observations_opposite_choices(self):
        rows = proof.examples()['even_gaps']
        self.assertEqual(rows[0]['observed'], rows[1]['observed'])
        self.assertEqual(rows[0]['hits'], [1,1,1])
        self.assertEqual(rows[1]['hits'], [1,0,1])
        obs = rules.Belief()
        for cue, eat, rise in ((-1,1,1), (0,0,0), (1,0,0), (0,0,0), (-1,1,1)):
            obs.before(cue)
            obs.observe(cue, eat, rise)
        self.assertEqual(obs.reversing(), F(1,2))
        self.assertEqual(obs.paying(-1), 1)

    def test_exact_likelihood(self):
        p = F(1,32)
        for n in (1, 2, 7, 16):
            obs = rules.Belief(p=p)
            obs.before(-1)
            obs.observe(-1, True, True)
            obs.before(0)
            for j in range(n):
                obs.before(1)
                obs.observe(1, j==n-1, j==n-1)
            self.assertEqual(obs.reversing(), (1+(1-2*p)**n)/2)

    def test_fair_mode_has_no_predictable_return(self):
        obs = rules.Belief(q=F(1,2))
        for cue in (1, -1, -1, 1):
            obs.before(cue)
            self.assertEqual(obs.paying(cue), F(1,2))
            obs.observe(cue, True, True)
            obs.before(0)

    def test_clean_lower_bounds(self):
        for name, states, pairs in (('switch',4,6), ('runs',6,15)):
            cert = proof.verify(name)
            self.assertEqual(cert['control_states'], states)
            self.assertEqual(len(cert['separating_cues']), pairs)
            self.assertEqual(cert['most_harmful_meals'], 2)
            self.assertEqual(proof.verify_meal_law(name), 64)


class Tables(unittest.TestCase):
    def test_single_bits(self):
        code = rules.four_state_code()
        self.assertEqual(exact.classify(code), exact.TOGGLE)
        other_encoding = edges.table(*edges.FULL)
        for i in range(4):
            for cue in rules.CUES:
                for rise in range(1+rules.action(i,cue)):
                    self.assertEqual(exact.destination(code,i,cue,rise),
                                     exact.destination(other_encoding,i,cue,rise))
        for k in range(60):
            other = code ^ (1<<k)
            if any(((other >> (3*i))&7) in (2,5) for i in range(4)):
                with self.assertRaises(ValueError):
                    exact.classify(other)
                continue
            category = exact.classify(other)
            self.assertEqual(category>0, exact.first_error(other) is None)
            self.assertEqual(category==exact.TOGGLE, exact.universal(other,0))

    def test_clean_does_not_imply_full(self):
        for i in range(4):
            for j in range(4):
                code = edges.table(i,j)
                self.assertIsNone(exact.first_error(code))
                self.assertEqual(exact.classify(code)==exact.TOGGLE, (i,j)==edges.FULL)

    def test_parity_equivalence(self):
        self.assertEqual(len(parity.certificate()['suffixes']),28)
        for i in range(8):
            rows, targets = parity.reference(i)
            for j in range(8):
                self.assertEqual(parity.matches(rows,targets,j), i==j)
        rows, targets = parity.reference()
        for k in range(48):
            i, cue = divmod(k//2, 3)
            masked = bool(k%2 and not rules.action(i, cue-1))
            for bit in (1,2,4):
                altered = targets.copy()
                altered[k] ^= bit
                self.assertEqual(parity.matches(rows,altered),masked)


class Predictions(unittest.TestCase):
    def test_closed_form(self):
        for rule in ('hold','reverse','switch'):
            for q in (0, F(1,19), F(1,2)):
                for p in (0, F(1,8), F(1,2)):
                    self.assertEqual(rates.closed(rule,q,p,F(1,7)),
                                     rates.stationary(rule,q,p,F(1,7)))
        self.assertEqual(rates.stationary('switch',F(1,16))['resumption'], F(38,41))
        self.assertEqual(rates.stationary('switch',0,F(1,32))['signed'], F(64,71))

    def test_reproduction(self):
        self.assertEqual(report.build(),json.loads((HERE/'results.json').read_bytes()))
        records = edges.comparisons()
        self.assertEqual(records,json.loads((HERE/'edges.json').read_bytes()))
        self.assertEqual([r['tied_with_full'] for r in records[:3]], [15,0,3])
        self.assertEqual(records[1]['rows']['20']['exposed'],'1/164')
        self.assertGreater(F(records[1]['full_minus_best_other']),0)
        self.assertLess(F(records[3]['full_minus_best_other']),0)
