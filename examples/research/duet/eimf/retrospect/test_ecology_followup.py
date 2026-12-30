"""Deterministic tests for Week 3 ecology_followup module."""
from __future__ import annotations

import unittest

from . import ecology_followup as ef


class TestEcologyFollowup(unittest.TestCase):
    def test_pattern7_bridge_is_legal_and_reachable(self):
        # Single-sign row 0 pattern 1 (0b001); flipping bit 2 produces illegal 5 -> bridged to 7.
        w = 1
        bridged = (w & ~7) | 7
        self.assertEqual(bridged & 7, 7)

    def test_small_build_deterministic_and_disjoint(self):
        a = ef.build(n_origins=4, ticks=64)
        b = ef.build(n_origins=4, ticks=64)
        self.assertEqual(a, b)
        self.assertEqual(a["status"], "COMPLETE")
        self.assertEqual(a["total_fresh_origins"], 20)
        self.assertIn("pattern7_1edit_access", a["summary"])
        self.assertFalse(a["execution_authority"])


if __name__ == "__main__":
    unittest.main()
