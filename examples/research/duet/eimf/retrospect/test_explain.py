"""Regression cases for the detached W32 suffix search."""
from itertools import product
import unittest

from ...autopilot.lifetime.reversal import native
from .. import records
from . import explain


def _scalar(base=0):
    # h' = clip(-h - x). Only the second action reads the sign.
    return native.Model(dict(agent="7", first_strand="-1 0 0 1 0 0 0 0 0 -1", second_strand="",
                             factual_hidden="0", actual=str(int(base > 0)), gain="96",
                             prefix="0", oldest_first="0 0 0 0 0 0 0",
                             native_scores=f"0 {base} -100 -100 -100 -100 -100"))


class SuffixTests(unittest.TestCase):
    def test_ties_and_empty_word(self):
        pair = ((-1,), (1,))
        fixed = explain.search(_scalar(-96), pair, [0])
        self.assertEqual(fixed["status"], "EXCLUDED_FIXED_WINNER")
        self.assertEqual(fixed["certificate"]["lower_margins"][0]["minimum"], 0)
        split = explain.search(_scalar(96), pair, [0], depth=0, budget=0)
        self.assertEqual(split["witness"]["word"], [])
        self.assertEqual([o["winner"] for o in split["initial"]], [0, 1])

    def test_horizon_and_budget(self):
        model = _scalar()
        pair = ((-2,), (-3,))
        limited = explain.search(model, pair, (0, 1), depth=2)
        self.assertEqual(limited["status"], "EXCLUDED_THROUGH_BOUND")
        partial = explain.search(model, pair, (0, 1), depth=3, budget=7)
        self.assertEqual(partial["status"], "UNKNOWN")
        self.assertEqual(partial["layers"], limited["layers"])
        self.assertEqual(partial["transitions"], 6)
        self.assertEqual(partial["next_layer_cost"], 6)

    def test_counts_against_unmerged_words(self):
        pair = ((-2,), (-3,))
        result = explain.search(_scalar(), pair, [1, 0], budget=12)
        self.assertEqual(result, explain.search(_scalar(), pair, [0, 1], budget=12))
        self.assertEqual(result["status"], "DISTINGUISHED")
        self.assertEqual(result["witness"]["word"], [1, 0, 1])
        for layer in result["layers"]:
            expected = 0
            for word in product((0, 1), repeat=layer["depth"]):
                a, b = -2, -3
                for x in word:
                    a, b = -a-x, -b-x
                expected += (a > 0) != (b > 0)
            self.assertEqual(layer["separated"], expected)
            self.assertEqual(layer["words"], 2**layer["depth"])

    def test_saturation_blocks_affine_claim(self):
        result = explain.search(_scalar(), ((1,), (2,)), (0, 1, 1023))
        self.assertEqual(result["status"], "DISTINGUISHED")
        self.assertNotIn("affine_at_horizon", result["rules"][0])

    def test_reject_unsupported_domains(self):
        for alphabet in ((), (-1,), (1024,), (0, 0), (False,), (1.0,)):
            with self.assertRaises(ValueError):
                explain.search(_scalar(), ((-1,), (0,)), alphabet)
        for pair in (((), ()), ((-1024,), (0,)), ((0,),)):
            with self.assertRaises(ValueError):
                explain.search(_scalar(), pair, (0,))
        for options in (dict(depth=True), dict(depth=65), dict(budget=-1), dict(budget=300001)):
            with self.assertRaises(ValueError):
                explain.build(**options)


class ArchiveTests(unittest.TestCase):
    def test_original_draw_and_replay(self):
        result = explain.build()
        self.assertEqual([(w["tick"], w["assigned"], w["selected"], w["sampled"])
                          for w in result["waves"]], [(2382, 256, 28, 9), (57596, 256, 11, 9)])
        cases = [c for w in result["waves"] for c in w["cases"]]
        self.assertEqual(sum(c["status"] == "extinct" for c in cases), 21)
        sampled = {c["uid"]: c for c in cases if "search" in c}
        self.assertEqual(sum(c["search"]["status"] == "EXCLUDED_IDENTICAL"
                             for c in sampled.values()), 16)
        split = sampled[160214]["search"]
        self.assertEqual([r["separated"] for r in split["layers"]], [0]*8 + [45])
        self.assertEqual(split["layers"][-1]["words"], 43046721)
        self.assertEqual(split["transitions"], 292248)
        rule, = split["rules"]
        self.assertEqual(rule["row"], 0)
        self.assertEqual(rule["affine_at_horizon"], dict(initial=1, inputs=[1, -1]*4))
        self.assertTrue(all(o["winner"] == (5 if not o["parity"] and o["sign"] >= 0 else 0)
                            for o in rule["outcomes"]))
        witness = split["witness"]
        self.assertEqual(witness["word"], [62, 54]*4)
        self.assertEqual([o["state"][0] for o in witness["final"]], [2, -3])
        self.assertEqual([o["winner"] for o in witness["final"]], [5, 0])
        self.assertEqual(witness["sham"], witness["final"])
        self.assertEqual(len(witness["hybrids"]), 8)
        self.assertEqual(witness["sufficient_initial_rows"], [0])
        self.assertEqual(witness["shared_reset"]["winner"], 5)
        self.assertEqual(witness["silenced"]["winner"], 0)
        control = sampled[162423]
        self.assertEqual(control["search"]["certificate"]["winner"], 0)
        self.assertEqual(control["score_probe"]["nonzero"], 55)
        self.assertNotIn(55, control["search"]["alphabet"])
        self.assertEqual(control["score_probe"]["winners"], [0, 0])
        document = records.seal(explain.KIND, result)
        with self.assertRaises(ValueError):
            explain.verify(dict(document, execution_authority=True))
        # A newly computed digest alone cannot validate a modified witness.
        witness["word"][0] -= 1
        with self.assertRaisesRegex(ValueError, "explanation replay mismatch"):
            explain.verify(records.seal(explain.KIND, result))
