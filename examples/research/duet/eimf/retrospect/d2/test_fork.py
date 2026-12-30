"""One fixed displacement and the descendant's first state-dependent action."""

import shutil
import unittest
from unittest.mock import patch

from . import fork


class Displacement(unittest.TestCase):
    def test_hash_failure_cannot_return_a_result(self):
        with patch.dict(fork.PINS, {"capture.cpp": "0"*64}):
            report = fork.build()
        self.assertEqual(report["status"], "UNKNOWN")
        self.assertEqual(report["reason"], "PARITY_FAILED")
        self.assertNotIn("final_censuses", report)

    def test_trace_detects_corrupt_update(self):
        # The digest and the per-decision check are independent.
        row = b"D 50593 133 152446 152271 50570 -1 0 66 0 0 810280583905968908 3 0 -1 2"
        with self.assertRaisesRegex(fork.Unavailable, "action reconstruction"):
            fork._trace([row] * 44030, 1)

    @unittest.skipUnless(shutil.which("c++"), "D2 replay requires C++17")
    def test_native_fork(self):
        result = fork.build()
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["evidence"]["records_per_trajectory"], 121)
        self.assertEqual(result["evidence"]["aligned_decisions_per_arm"], 44030)
        self.assertEqual([x["serial"] for x in result["lineage"]], [151943, 152271, 152446])
        first = result["first_difference"]
        self.assertEqual((first["state_tick"], first["action_tick"]), (50593, 50599))
        self.assertEqual(first["episode"], ".bAbA.b")
        self.assertEqual(first["local_energy_difference"], 9)
        self.assertEqual([x["energy_after"] for x in first["arms"]], [73, 64, 64, 73])
        self.assertEqual([x["states_after"][-1] for x in first["arms"]], [3, 3, 3, 1])
        final = result["final_censuses"]
        self.assertEqual([x["focal_direct_births"] for x in final], [0, 4, 4])
        self.assertEqual([x["kin_including_focal"] for x in final], [0, 256, 0])
        self.assertEqual([x["uninterrupted_exact"] for x in final], [0, 124, 0])
        self.assertEqual([x["total_exact"] for x in final], [0, 124, 2])
