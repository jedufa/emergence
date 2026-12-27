"""Small deterministic tests. The full archival replay is trace.py."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("roots_trace", HERE/"trace.py")
trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace)


class RootTests(unittest.TestCase):
    def test_two_different_blank_starts(self):
        for end, uid in [(1, 258), (23594, 71029)]:
            picked, loci, edits = trace.inherit([], end-1, uid, 1, 0)
            self.assertEqual((picked, loci, edits), (1, [0]*10, ""))

    def test_actual_edge_draw_on_blank_background(self):
        picked, loci, edits = trace.inherit([0]*90, 49925, 155667, 1, 6)
        self.assertEqual(trace.layout(6)[63], ("edge", 4, 1))
        self.assertEqual((picked, len(loci), edits, loci[63]), (0, 90, "63:0>-1", -1))

    def test_isolated_detector(self):
        short, long = [0]*52, [0]*90
        long[10] = long[52] = 1
        long[54], long[59] = -2, 2
        for weight, differences in ((-1, [4, -6]), (0, [75, 75]), (-1, [4, -6])):
            long[63] = weight
            net = trace.circuit(short, long)
            self.assertEqual(trace.comparator(net), weight == -1)
            for x, expected in zip([71, 81], differences):
                h, out = trace.compute(net, [x, 75])
                self.assertEqual((h[1], h[4]), (75, expected))
                self.assertEqual(out[5]-out[0], 384*trace.sign(expected))

    def test_nonconstant_first_unit_rejects_simple_formula(self):
        loci = [0]*70
        loci[0] = loci[10] = loci[19] = loci[52] = loci[59] = 1
        loci[63] = -1
        self.assertFalse(trace.comparator(trace.circuit(loci, [])))

    def test_changed_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder/"counters.csv").write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                trace.counters(folder)


if __name__ == "__main__":
    unittest.main()
