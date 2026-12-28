"""Detached checks including analytical boundary and competing hypotheses."""
import unittest

if __package__:
    from . import verify_horizon as v
else:
    import verify_horizon as v


class Horizon(unittest.TestCase):
    def test_records(self):
        v.verify()

    def test_age_cutoff(self):
        rows = [line.split()[1:] for line in (v.HERE / "records.txt").read_text().splitlines()
                if line.startswith("pairs ")]
        boundary = {int(w): int(hits) for w, gap, alt, _, _, _, hits in rows
                    if int(w) == int(gap)+1 and alt == "0"}
        self.assertEqual(boundary, {2: 37, 3: 37, 4: 10, 5: 11, 6: 5})
        self.assertEqual(sum(int(n) for w, gap, alt, n, *_ in rows
                             if int(w) <= int(gap) and alt == "0"), 13824)

    def test_mask_and_restoration(self):
        cases = {(row[1], row[2], row[3]): row[-3] for row in v.oracle.examples()}

        def actions(label, altered):
            return tuple(cases[label, prior, altered] for prior in (27, 39))

        self.assertEqual(actions("edge_cut", 0), (5, 5))
        self.assertEqual(actions("edge_restored", 0), (5, 0))
        self.assertEqual(actions("masked", 0), (5, 5))
        self.assertEqual(actions("masked", 1), (0, 5))
        self.assertEqual(actions("silent", 1), (0, 0))

    def test_same_draw_is_forced(self):
        # Check the addresses directly, independently of food-sign agreement.
        forced = boundary_matches = 0
        for site in range(1024):
            for tick in range(57616, 57632):
                offset = v.oracle.sample(0x71d114, site, tick % 2, 0) % 8
                same_draw = (tick // 2 + offset) % 8 != 0
                agree = v.oracle.spoiled(site, tick) == v.oracle.spoiled(site, tick-2)
                if same_draw:
                    self.assertTrue(agree)
                    forced += 1
                else:
                    boundary_matches += agree
        self.assertEqual((forced, boundary_matches), (14336, 1091))

    def test_payoff_control(self):
        same, adjacent = v.oracle.food()
        self.assertGreater(same[6], max(adjacent[6], same[8], 0))
        self.assertEqual((same[7], adjacent[7]), (0, 0))


if __name__ == "__main__":
    unittest.main()
