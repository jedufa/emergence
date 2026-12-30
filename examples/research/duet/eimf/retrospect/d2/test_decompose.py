"""Deterministic tests for D2 tracker algebraic and causal decomposition."""
from __future__ import annotations

import unittest

from .machine import canonical, compare
from . import decompose


class TestDecompose(unittest.TestCase):
    def test_algebra_equivalences_and_silent_exposure(self):
        report = decompose.algebra_report()
        self.assertEqual(report["status"], "COMPLETE")
        eq = report["equivalences"]
        for s in range(4):
            row = eq[f"tracker:{s}"]
            self.assertTrue(row["always_flip_eq_always_flip_freeze_v_block"])
            self.assertTrue(row["never_flip_eq_never_flip_freeze_v_block"])
            if row["v0"] == 0:
                self.assertTrue(row["freeze_v_eq_never_flip_block"])
                self.assertFalse(row["freeze_v_eq_always_flip_block"])
            else:
                self.assertFalse(row["freeze_v_eq_never_flip_block"])
                self.assertTrue(row["freeze_v_eq_always_flip_block"])
            self.assertEqual(row["neighbors"]["silent_free_count"], 16)
            self.assertEqual(row["neighbors"]["silent_block_only_count"], 0)
            self.assertEqual(row["neighbors"]["behavior_altering_count"], 40)
            for name, info in row["ablation_witnesses_block"].items():
                self.assertEqual(info["verdict"], "DIFFERENT", name)
                self.assertTrue(info["witness"])
        demo = report["silent_variant_exposure_demo"]
        self.assertEqual(demo["one_bit_neighbor_divergences"], 0)
        self.assertEqual(demo["two_edit_verdict"], "DIFFERENT")
        self.assertTrue(demo["two_edit_witness"])

    def test_encode_taster_matches_canonical(self):
        for p0 in (0, 1):
            t_word = decompose.encode_taster(p0)
            self.assertEqual(compare(f"taster:{p0}", t_word, "free")["verdict"], "MATCH")
            self.assertEqual(compare(f"taster:{p0}", t_word, "block")["verdict"], "MATCH")

    def test_variant_roundtrip_and_semantics(self):
        w = int(decompose.algebra_report()["equivalences"]["tracker:3"]["canonical_word"])
        labels = decompose.decode_tracker_labels(w)
        self.assertEqual(decompose.encode_variant(w, labels, "intact_child"), w)
        # Flip one transition in tracker:3 to change harm -> dv.
        for bit in range(12, 60):
            pw = w ^ (1 << bit)
            if canonical(pw, "free") != canonical(w, "free"):
                sem = decompose.classify_edit_semantics(pw, w)
                self.assertEqual(sem["bit"], bit)
                self.assertEqual(sem["site"], "transition")
                break

    def test_small_pilot_driver_parity_and_sham(self):
        # Donor 6000256..6000259 against pinned archive census; fast smoke test.
        report = decompose.build(mode="pilot", count=4, reps=2, jobs=2, inheritance="both")
        self.assertEqual(report["status"], "COMPLETE")
        for inh in ("normal", "held"):
            self.assertEqual(report["results"][inh]["assigned"], 4)
            self.assertEqual(len(report["results"][inh]["pairs_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
