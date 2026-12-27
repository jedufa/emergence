"""Small checks that do not depend on a successful run."""
import unittest

from examples.research.duet.experience.opening import test_opening
from examples.research.duet.experience.opening.gradual import audit, radius, radius_audit as ra


class RadiusTest(unittest.TestCase):
    def test_exact_shadow_table(self):
        v = dict.fromkeys(ra.HEADER, 0)
        v.update(with_gather=17, adjacent=17, rich=16, spent=256, gathers=2, ready4=2,
                 potential=1, first_allowed=17, first_birth=17, first_gathers=2,
                 eligible=17, mutual=17, gathering=1, parent4=2, gather_parents=2,
                 admitted=1, mutual_gather=1, max_parent_density=8, w_only=1)
        ra.check_local(v, v, 8)
        for change in (dict(w_only=0, both=1), dict(max_parent_density=9), dict(neither=1),
                       dict(max_parent_density=3), dict(max_parent_density=0)):
            bad = dict(v, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                ra.check_local(bad, bad, 8)

    def test_empty_entrants(self):
        raw = [test_opening.extinct(radius, name) for name in radius.ARMS]
        data = audit.encode(ra.HEADER, (rows[0] for rows in raw))
        _, records, original = ra.read(data, [1])
        self.assertEqual(original["panel.csv"], audit.encode(ra.HEADER, sum(raw, [])))
        self.assertEqual(list(ra.changes(records)), [])
        summary = list(ra.windows(records))
        self.assertEqual(len(summary), 16)
        self.assertTrue(all(v["n"]==0 for v in summary if v["group"]=="entrants"))
        self.assertTrue(all(v["n"]==1 for v in summary if v["group"]=="all"))

    def test_exact_fraction_directions(self):
        for a,b,word in (((1,2),(2,3),"up"), ((1,2),(2,4),"same"), ((3,4),(1,3),"down"),
                         ((1,2),(0,0),"undefined"), ((0,0),(1,2),"undefined")):
            self.assertEqual(ra.compare(a,b,0,1), word)


if __name__=="__main__":
    unittest.main()
