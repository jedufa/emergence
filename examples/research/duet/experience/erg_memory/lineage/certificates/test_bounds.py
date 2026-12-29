"""Small exact tables, signed directions and deliberate certificate corruption."""
from itertools import combinations, combinations_with_replacement
import unittest

if __package__:
    from . import bounds as b
    from . import search
else:
    import bounds as b
    import search


def stats(masks):
    return tuple(sum(row[i] for i in masks) for row in b.ROWS)


def mask(*codes):
    return sum(1 << b.CODES.index(k) for k in codes)


def parity_pattern(i):
    # Three free bits. All remaining bits are constant, copies or complements.
    x, y, z = (i >> j & 1 for j in range(3))
    bits = (0, x, 1-x, 0, x, 1-x, y, z, 1-z, 1-y)
    return sum(v << j for j, v in enumerate(bits))


class Bounds(unittest.TestCase):
    def test_definitions(self):
        for bits, row in zip(b.PATTERNS, b.EVENTS, strict=True):
            z = dict(zip(b.CODES, bits, strict=True))
            for rule in "CF":
                for u, v in combinations("WRX", 2):
                    a, p, q = z[rule], z[u+rule], z[v+rule]
                    both = (abs(a-p)+abs(a-q)-abs(p-q))//2
                    key = rule+"_"+u+v
                    self.assertEqual(row[key+"_losses"], a*both)
                    self.assertEqual(row[key+"_gains"], (1-a)*both)
            for t in "WRX":
                c, f, u, v = z["C"], z["F"], z[t+"C"], z[t+"F"]
                self.assertEqual(row[t+"_signed"], c*f-c*v-u*f+u*v)
                self.assertEqual(row[t+"_both"], (c != u) and (f != v))
                same = row[t+"_losses"] + row[t+"_gains"]
                opposite = row[t+"_C_loses_F_gains"] + row[t+"_C_gains_F_loses"]
                self.assertEqual(row[t+"_same"], same)
                self.assertEqual(row[t+"_opposite"], opposite)
                self.assertEqual(row[t+"_both"], same+opposite)
                self.assertEqual(row[t+"_signed"], same-opposite)
        c = mask("C", "WC", "RC", "XC")
        f = mask("F", "WF", "RF", "XF")
        for rule, alive, other, sign in (("C", c, f, 1), ("F", f, c, -1)):
            for extra in (0, mask("B"), mask("XB"), mask("B", "XB")):
                row = b.EVENTS[alive | extra]
                self.assertEqual(row["robust_"+rule], 1)
                self.assertEqual(row["robust_C_minus_F"], sign)
                self.assertEqual(row["robust_C_minus_F_no_blank"], sign if not extra else 0)
            for bit in (1 << j for j in range(10) if ((alive | other) >> j) & 1):
                self.assertEqual(b.EVENTS[alive ^ bit]["robust_"+rule], 0)
            self.assertEqual(b.EVENTS[mask("X"+rule)][rule+"_X_without_WR"], 1)
        self.assertEqual(b.EVENTS[mask("C", "WF")]["W_C_loses_F_gains"], 1)
        self.assertEqual(b.EVENTS[mask("F", "WC")]["W_C_gains_F_loses"], 1)

    def test_inputs(self):
        masks = [0, 3, 5, 65, 709, 840, 1023]
        inputs = stats(masks)
        codes = list(reversed(b.CODES))
        singles = [sum(bool(i & mask(k)) for i in masks) for k in codes]
        joints = [sum(i & mask(a, c) == mask(a, c) for i in masks)
                  for a, c in combinations(codes, 2)]
        self.assertEqual(b.margins(len(masks), codes, singles, joints), inputs)
        cohort = b.s.a.Cohort(len(masks))
        cohort.alive = dict(zip(b.CONDITIONS, inputs[1:11], strict=True))
        edges = map(frozenset, combinations(b.CONDITIONS, 2))
        cohort.shared = dict(zip(edges, inputs[11:], strict=True))
        self.assertEqual(b.observed(cohort), inputs)
        cohort.shared.popitem()
        with self.assertRaises(ValueError):
            b.observed(cohort)
        for args in [(codes, singles, joints[:-1]), (codes, singles, [True]+joints[1:]),
                     (codes, singles, [len(masks)]+joints[1:]), (codes, singles[1:], joints),
                     (codes[:-1]+codes[:1], singles, joints)]:
            with self.assertRaises(ValueError):
                b.margins(len(masks), *args)

    def test_rounding_and_corruption(self):
        # The upper proof all_ten <= (B+C)/2 gives floor(3/2).
        inputs = stats([1, 1023])
        obj = b.OBJECTIVES["all_ten"]
        proof = dict(weights=[0, -1, -1]+[0]*53, scale=2, witness=[[1, 1], [1023, 1]])
        self.assertEqual(b.endpoint(proof, inputs, obj, -1), (1, 1))
        # A lower bound of C passes on these two occupied cells but fails on other patterns.
        wrong = dict(proof, weights=[0, 0, 1]+[0]*53, scale=1)
        with self.assertRaises(ValueError):
            b.endpoint(wrong, inputs, obj, 1)
        for field, value in [("weights", [0]*55), ("weights", [0, True]+[0]*54),
                             ("scale", 0), ("scale", True), ("witness", [[1, 1]]),
                             ("witness", [[1, 1], [1023, 1], [1023, 1]]),
                             ("witness", [[1023, 1], [1, 1]]), ("witness", [[1, -1]]),
                             ("witness", [[1, 1.0], [1023, 1]]), ("witness", [[1024, 2]])]:
            with self.assertRaises(ValueError):
                b.endpoint({**proof, field: value}, inputs, obj, -1)
        # robust_C_minus_F >= -1 + C/2 gives ceil(-3/2).
        f = mask("F", "WF", "RF", "XF")
        proof = dict(weights=[-2, 0, 1]+[0]*53, scale=2, witness=[[f, 1], [1023, 1]])
        self.assertEqual(b.endpoint(proof, stats([f, 1023]), b.OBJECTIVES["robust_C_minus_F"], 1),
                         (-1, -1))

    def test_report_open_gaps(self):
        inputs = stats([0])
        def proof(value):
            return dict(weights=[value]+[0]*55, scale=1, witness=[[0, 1]])
        records = {k: dict(lower=proof(min(obj)), upper=proof(-max(obj)))
                   for k, obj in b.OBJECTIVES.items()}
        result = b.verify(records, inputs)
        self.assertEqual(result["robust_C_minus_F"],
                         dict(bounds=[-1, 1], attained=[0, 0], sharp=False))
        records.pop("R_signed")
        with self.assertRaises(ValueError):
            b.verify(records, inputs)

    def test_saved(self):
        if not b.FILE.exists():
            self.skipTest("awaiting ten-way certificates")
        verified = b.saved(b.published())
        summary = b.HERE / "bounds.json"
        if summary.exists():
            self.assertEqual(verified, b.s.a.v.read(summary))

    def test_optional_search(self):
        try:
            import scipy.optimize
        except ImportError:
            self.skipTest("optional SciPy search")
        masks = tuple(map(parity_pattern, range(8)))
        inputs = stats([masks[i] for i in (0, 3, 5, 6)])
        tables = [t for t in combinations_with_replacement(masks, 4) if stats(t) == inputs]
        self.assertEqual(len(tables), 2)
        result = b.verify(search.solve(inputs), inputs)
        for name, obj in b.OBJECTIVES.items():
            values = [sum(obj[i] for i in t) for t in tables]
            self.assertEqual(result[name]["bounds"], [min(values), max(values)])
            self.assertTrue(result[name]["sharp"])
        self.assertEqual(result["robust_C_minus_F"]["bounds"], [-1, 1])
        self.assertEqual(result["W_signed"]["bounds"], [-1, -1])


if __name__ == "__main__":
    unittest.main()
