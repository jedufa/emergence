import itertools
import unittest

from . import bounds, census, native


class BoundsTests(unittest.TestCase):
    def test_interval_enclosure(self):
        for family in census.FAMILIES:
            for r in census.read(census.HERE / "data", family):
                if not r["capture"]:
                    continue
                m = native.Model(r["capture"])
                box = tuple((v-4, v+4) for v in m.initial)
                outer = bounds.advance(m, box, (12, 84))
                for state in itertools.product(*box):
                    for x in (12, 40, 84):
                        h = m.step(state, x, False)
                        self.assertTrue(all(lo <= v <= hi for v, (lo, hi) in zip(h, outer, strict=True)))
                        self.assertIn(native.winner(m.score(h)), bounds.choices(m, outer))

    def test_no_timeout_exclusion(self):
        self.assertEqual(bounds.can_score(None, ((0, 9),), (), (), 0)["status"], "unknown")
        left, right = tuple(bounds.split(((-3, 5), (1, 2))))
        self.assertEqual(left, ((-3, 1), (1, 2)))
        self.assertEqual(right, ((2, 5), (1, 2)))

    def test_reductions(self):
        data = bounds.report()["families"]
        self.assertEqual([data[f]["structural"] for f in census.FAMILIES], [66, 54])
        for family in census.FAMILIES:
            report = data[family]
            self.assertEqual((report["cue"], report["scalar"], report["unresolved"]), (3, 1, 0))
            case = next(v for v in report["reviewed"] if v["status"] == "scalar")
            self.assertEqual(sum(case["certificate"]["patterns"].values()), 2047)
            self.assertEqual(case["certificate"]["maxima"], [2] * 4)

    def test_broken_symmetry(self):
        r = next(r for r in census.read(census.HERE / "data", "order") if r["seed"] == 1793302850)
        model = native.Model(r["capture"])
        self.assertEqual(bounds.reduce_model(model)[0], "signed-copies")
        model.initial = (66, 1, -66)
        self.assertIsNone(bounds.reduce_model(model))

    def test_capable_counterexample(self):
        # A hypothetical motor that follows the sign of a centered level
        # can distinguish both sides. A witness must remain unresolved.
        class Controller:
            sense, links = (1,), ((0,),)

            def score(self, state):
                return (state[0], -2, -2, -2, -2, -state[0], -2)
        result = bounds.can_score(Controller(), ((0, 0),), ((-1, -2), (1, 2), (-1, -1), (1, 1)), (5, 0, 5, 0))
        self.assertEqual(result["status"], "relaxed-witness")
