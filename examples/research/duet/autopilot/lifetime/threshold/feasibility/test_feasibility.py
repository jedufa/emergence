"""Small brute-force checks, an algebraic control and adversarial receipts."""
from copy import deepcopy
from itertools import product
import json
import random
import unittest

from . import native, replay, scan, common


class SearchTests(unittest.TestCase):
    def test_complementary_coverage(self):
        for n, expected in zip(scan.LENGTHS, [1, 3, 10, 35], strict=True):
            orders = set(scan.orders(n))
            other = {tuple(1-x for x in q) for q in orders}
            self.assertEqual(len(orders), expected)
            self.assertTrue(orders.isdisjoint(other))
            self.assertEqual(orders | other, {q for q in product((0, 1), repeat=n)
                                               if sum(q)*2 == n})

    def test_signed_affine_constraints(self):
        rng = random.Random(169945)
        for _ in range(80):
            b = [rng.randrange(-512, 513) for _ in range(7)]
            m = [rng.randrange(-8, 9) for _ in range(7)]
            for gap in (1, 4):
                expected = [0]*7
                for cue in range(-16, 128):
                    scores = [u+cue*v for u, v in zip(b, m, strict=True)]
                    if replay.margins(scores) >= gap:
                        expected[scores.index(max(scores))] |= 1 << (cue+16)
                self.assertEqual([scan.winners(b, m, k, gap) for k in range(7)], expected)
        self.assertEqual(scan.winners([0]*7, [0]*7, 0, 1), 0)

    def test_order_and_first_witness(self):
        sets = [[x for x in range(4) if (mask >> x) & 1] for mask in range(16)]
        for r, m, g in product(range(16), repeat=3):
            expected = next(((x, y, z) for x, y, z in product(sets[r], sets[m], sets[g])
                             if x < y < z or x > y > z), None)
            self.assertEqual(scan.first_line(r, m, g), expected)

    def test_variable_offers_do_not_imply_a_threshold(self):
        menu = scan.witnesses([1, 0, 0], [0, 2, 0], [0, 0, 4])
        self.assertEqual(set(menu), {'single', 'menu'})
        horizontal = scan.witnesses([4, 0, 0], [2, 0, 0], [1, 0, 0])
        self.assertEqual(horizontal['scent'], [[7, -14], [7, -15], [7, -16]])
        vertical = scan.witnesses([0, 0, 1], [0, 1, 0], [1, 0, 0])
        self.assertEqual(vertical['stock'], [[9, -16], [8, -16], [7, -16]])

    def test_full_neighborhood_including_edges(self):
        self.assertEqual(scan.interior([7, 7, 7]), [0, 2, 0])
        for i, j in product(range(3), repeat=2):
            rows = [7]*3
            rows[i] ^= 1 << j
            self.assertEqual(scan.interior(rows), [0]*3)

    def test_priority_of_one_stock_and_ordering(self):
        food = {(85, 0), (12, -4)}
        cases = [{(85, 50), (31, -15)}, {(85, 0), (31, 0)}, {(85, -15), (31, 16)}]
        _, plan = common.select(food, cases)
        self.assertFalse(plan['separate_stock'])
        self.assertEqual(plan['points'], [[85, 50], [85, 0], [85, -15]])
        _, plan = common.select({(12, -4)}, cases)
        self.assertTrue(plan['separate_stock'])
        self.assertEqual(plan['points'][1], [31, 0])


class SelectedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.item, cls.cap = next((r, c) for r, c in native.t.o.entries()
                                 if r['seed'] == common.SEED)
        cls.result = json.loads((native.HERE/'results.json').read_bytes())
        cls.samples = json.loads((native.HERE/'calibration.json').read_bytes())['samples']
        cls.tape = native.tape(cls.samples)

    def test_zero_and_inverse_are_real_cases(self):
        data = self.result['common']
        rows = data['states']
        self.assertEqual([side[-1] for side in rows['101010']], [[10, 6], [10, -36]])
        self.assertEqual([side[-1] for side in rows['01101010']], [[8, 0], [8, -28]])
        self.assertEqual([side[-1] for side in rows['01010110']], [[8, -28], [8, 0]])
        seen = {}
        for route in common.routes(data):
            if route['food'][0] != data['design']['feeder']:
                continue
            args = self.item, self.cap, route, self.tape
            proof = common.audit(replay.reconstruct(*args), *args, data)
            seen[route['order']] = next(c['actions'] for c in proof['centers']
                                        if c['offer'] == data['design']['points'][1])
        self.assertEqual(seen, {'101010': [0, 5], '01101010': [0, 5], '01010110': [5, 0]})

    def test_bad_fee_and_false_control(self):
        invalid = deepcopy(self.samples)
        invalid[4][3][10] = 1
        with self.assertRaises(ValueError):
            native.tape(invalid)
        route = next(common.routes(self.result['common']))
        args = self.item, self.cap, route, self.tape
        rows = replay.reconstruct(*args)
        # One center after four intact neighbors, then the exchange row on A.
        idx = 2*len(route['order']) + 4*2 + 2
        for row, field in ((0, 1), (2, 12), (idx, 19), (idx+1, -1)):
            with self.subTest(row=row, field=field):
                bad = deepcopy(rows)
                bad[row][field] += 1
                with self.assertRaises(ValueError):
                    replay.audit(bad, *args)

    def test_scan_counts_and_direction_overlap(self):
        for label in ('scan', 'repeated'):
            uids = self.result[label]['uids']
            self.assertEqual(uids['robust/either/scent'], 1)
            self.assertEqual(uids['robust/either/stock'], 4)
            self.assertEqual(uids['robust/aligned/stock'], 2)
            self.assertEqual(uids['robust/inverse/stock'], 4)
        self.assertEqual(self.result['scan']['uids']['acquired'], 121)
