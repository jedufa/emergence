"""Cross-check estimates against a known six-way table, never imputed in the study."""
from itertools import combinations
import random
import unittest

if __package__:
    from . import stability as s
else:
    import stability as s


def cohort(rows):
    c = s.a.Cohort(len(rows), dict.fromkeys(range(3), len(rows)))
    for i, cond in enumerate(s.SIX):
        c.alive[cond] = sum(r[i] for r in rows)
    for i,j in combinations(range(6),2):
        c.shared[frozenset((s.SIX[i],s.SIX[j]))] = sum(r[i]*r[j] for r in rows)
    return c


class Checks(unittest.TestCase):
    def assert_matches(self, masks):
        rows = [tuple((m>>i)&1 for i in range(6)) for m in masks]
        touched = min(3,len(rows))
        result = s.measure(cohort(rows), touched)
        for i,j in combinations(range(3),2):
            record = result["preservation"][s.label(s.RULES[i],s.RULES[j])]
            signs = [(r[i]-r[j])*(r[i+3]-r[j+3]) for r in rows]
            self.assertEqual(record["signed"],sum(signs))
            for key,sign in [("same",1),("reversed",-1)]:
                lo,hi = record[key+"_outer_bounds"]
                self.assertLessEqual(lo,signs.count(sign))
                self.assertLessEqual(signs.count(sign),hi)
            margins = [2*v-abs(r[i]-r[j]) for v,r in zip(signs,rows)]
            self.assertEqual(record["margin"],sum(margins))
            worst = sum(margins) - min(touched, margins.count(1))
            self.assertLessEqual(record["minimum_margin_after_omissions"],worst)
        split = result["split"]
        self.assertEqual(split["ordinary"],sum(len(set(r[:3]))>1 for r in rows))
        self.assertEqual(split["exchanged"],sum(len(set(r[3:]))>1 for r in rows))
        self.assertLessEqual(split["unchanged_at_least"],
            sum(len(set(r[:3]))>1 and r[:3]==r[3:] for r in rows))

    def test_all_types(self):
        for mask in range(64):
            self.assert_matches([mask])
        self.assert_matches(list(range(64)))

    def test_mixtures(self):
        rng = random.Random(20261228)
        for _ in range(100):
            self.assert_matches([rng.randrange(64) for __ in range(53)])

    def test_unidentified_and_ties(self):
        c = cohort([(1,)*6])
        self.assertIsNone(s.measure(c,0)["joint"])
        c.shared.clear()
        r = s.measure(c,0)
        self.assertEqual(len(r["missing"]),15)
        self.assertNotIn("joint", r)
        self.assertEqual(r["preservation"],{})

    def test_contradictory_triangle(self):
        c = cohort([tuple((m>>i)&1 for i in range(6)) for m in range(64)])
        # Two copies of the same event cannot be mutually exclusive.
        for i,j,k in ((0,1,32),(0,5,32),(1,5,0)):
            c.shared[frozenset((s.SIX[i],s.SIX[j]))] = k
        with self.assertRaisesRegex(ValueError, 'infeasible'):
            s.measure(c,0)

    def test_missing_edge(self):
        c = cohort([(1,0,1,1,0,1),(0,1,0,0,1,0)])
        self.assertTrue(s.measure(c,0)["preservation"]["blank_vs_copy"]["passes"])
        c.shared.pop(frozenset((s.RULES[0], s.X[s.RULES[1]])))
        data = s.measure(c,0)
        self.assertEqual(len(data["missing"]),1)
        self.assertNotIn("blank_vs_copy", data["preservation"])
        self.assertNotIn("joint",data)


if __name__ == "__main__":
    unittest.main()
