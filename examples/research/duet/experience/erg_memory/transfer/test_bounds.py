"""Small independent checks on the transmission classification and public proofs."""
from copy import deepcopy
import unittest

from . import bounds as h


class TestBounds(unittest.TestCase):
    def test_patterns(self):
        for i, flags in enumerate(h.EVENTS):
            alive = {k for j, k in enumerate(h.b.CODES) if i & (1 << j)}
            x = alive & {'XB', 'XC', 'XF'}
            y = alive & {'B', 'C', 'F'}
            self.assertEqual(flags['net'], int(bool(x)) - int(bool(y)))
            self.assertEqual(flags['net'], flags['exchange_only'] - flags['ordinary_only'])
            self.assertEqual(flags['turnover'], flags['exchange_only'] + flags['ordinary_only'])
            self.assertEqual(flags['exchange_exclusive'], bool(alive) and alive == x)
            self.assertEqual(flags['exchange_single'], len(alive) == 1 and alive == x)
            self.assertEqual(flags['exchange_single'], sum(flags['single_X'+k] for k in 'BCF'))
            self.assertEqual(flags['ordinary_exclusive'], bool(alive) and alive == y)
            self.assertEqual(flags['ordinary_single_ten'], len(alive) == 1 and alive == y)
            for k, other in [('C', 'F'), ('F', 'C')]:
                four = {k, 'W'+k, 'R'+k, 'X'+k}
                self.assertEqual(flags[k+'_both'], four-{'X'+k} <= alive)
                self.assertEqual(flags[k+'_all'], four <= alive)
                self.assertEqual(flags['robust_'+k], four <= alive and
                                 not any(a.endswith(other) for a in alive))

    def test_older_evidence(self):
        old = h.e.v.verify()
        blocks = h.earlier(old)
        self.assertEqual(blocks['38_792']['exchange_only']['bounds'], [5, 5])
        self.assertEqual(blocks['38_792']['exchange_single']['bounds'], [4, 4])
        self.assertEqual(blocks['792_2048']['net']['bounds'], [-3, -2])
        full = h.pool(list(blocks.values()))
        self.assertEqual(full['exchange_only']['bounds'], [5, 26])
        self.assertEqual(full['robust_gap']['bounds'], [2, 72])
        self.assertEqual(full['exchange_single']['bounds'], [4, 24])
        self.assertEqual(full['C_both']['bounds'], [127, 132])
        self.assertEqual(full['F_both']['bounds'], [90, 93])

    def test_corruption(self):
        doc = h.e.v.read(h.HERE/'proof_38_792.json')
        for field in ('weights', 'witness', 'scale'):
            damaged = deepcopy(doc)
            proof = damaged['certificates']['net']['lower']
            if field == 'weights':
                proof[field][0] += 100
            elif field == 'witness':
                proof[field][0][1] += 1
            else:
                proof[field] = False
            with self.assertRaises(ValueError):
                h.verify(doc['margins'], damaged)
