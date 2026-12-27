"""Small synthetic failures for the changing local eligibility audit."""
import unittest

from examples.research.duet.experience.opening import test_opening
from examples.research.duet.experience.opening.gradual import audit, panel


class GradualTest(unittest.TestCase):
    def test_seed_and_schedule_identity(self):
        self.assertEqual(len(set(panel.SEEDS + panel.REPEAT)), 72)
        self.assertLess(max(panel.REPEAT), 2**32)
        self.assertEqual(len(set(map(panel.config, panel.ARMS))), 8)

    def test_retains_extinct_histories(self):
        raw = [test_opening.extinct(panel, name) for name in panel.ARMS]
        live_rows = [rows[0] for rows in raw]
        data = audit.encode(panel.HEADER, live_rows)
        full, _ = audit.audit(data, [1])
        self.assertEqual(full["panel.csv"], audit.encode(panel.HEADER, sum(raw, [])))
        for broken in (live_rows[:-1], live_rows + live_rows[:1], live_rows[::-1]):
            with self.assertRaises(ValueError):
                audit.audit(audit.encode(panel.HEADER, broken), [1])
        live_rows[3][0] = "b"*64
        with self.assertRaisesRegex(ValueError, "common A/T prefix"):
            audit.audit(audit.encode(panel.HEADER, live_rows), [1])

    def test_closed_and_tapered(self):
        v = dict.fromkeys(panel.HEADER, 0)
        v.update(with_gather=17, adjacent=17, rich=16, spent=256, gathers=2, ready4=2,
                 potential=1, first_allowed=17, first_birth=17, first_gathers=2,
                 eligible=17, mutual=17, gathering=1, parent4=2, gather_parents=2,
                 admitted=1, mutual_gather=1, gather_parents_1=2)
        audit.check_local(v, v, 5)
        v.update(gather_parents_1=0, gather_parents_2=2)
        audit.check_local(v, v, 4)
        with self.assertRaisesRegex(ValueError, "high-degree"):
            audit.check_local(v, v, 5)
        later = dict(v, gather_parents_2=0, gather_parents_5=2)
        for level in (4, 5):
            with self.assertRaisesRegex(ValueError, "after closure"):
                audit.check_local(later, v, level)

    def test_paired_worlds(self):
        cases = {(seed,name):dict(established=int(name=="PT"), end=0)
                 for seed in panel.SEEDS for name in panel.ARMS}
        pairs = list(audit.paired(cases, panel.SEEDS))
        self.assertEqual(len(pairs), 8)
        self.assertEqual(pairs[0]["wins"], 24)
        self.assertEqual(pairs[0]["adjusted"], 16/2**24)
        self.assertEqual(pairs[1]["ties"], 24)
        self.assertEqual(pairs[1]["adjusted"], 1)


if __name__ == "__main__":
    unittest.main()
