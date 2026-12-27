"""Run from this directory or pass this file to Python."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.internal import compare


class TestInternal(unittest.TestCase):
    def test_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checks"
            subprocess.run(compare.panel.FLAGS + [Path(__file__).with_name("checks.cpp"),
                                                   "-o", path], check=True)
            subprocess.run([path], check=True)

    @staticmethod
    def empty():
        rows = []
        for stage in compare.stages(8):
            row = dict.fromkeys(compare.HEADER[4:], 0)
            if stage == "founders":
                row.update(alive=256, paired=1792, visible=1792, triplets=1792, neither=1792)
            rows.append(list(map(str, (*compare.seeds(0, True), 8, stage, *row.values()))))
        return rows

    def test_identity_and_extinction(self):
        key = compare.seeds(0, True)
        rows = self.empty()
        compare.validate(key, 8, rows)
        with self.assertRaises(ValueError):
            compare.validate(key, 8, rows[:-1])
        with self.assertRaises(ValueError):
            compare.validate(compare.seeds(1, True), 8, rows)
        rows[1][compare.HEADER.index("ticks")] = "1"
        with self.assertRaises(ValueError):
            compare.validate(key, 8, rows)

    def test_invalid_replay(self):
        x = dict.fromkeys(compare.HEADER[4:], 0)
        x.update(ticks=1, decisions=100, checked=4, paired=3, visible=2, up=1, neither=2,
                 changed=1, safe=2, repeat_safe=1, gain_repeat=6, actual_rise=1)
        compare.totals(x, 5400, "intact")
        with self.assertRaises(ValueError):
            compare.totals(x, 5400, "cut")
        for key in ("ordered", "mutations", "reverse", "changed_cut", "gain_cut", "repeat_safe"):
            with self.assertRaises(ValueError):
                compare.totals(dict(x, **{key: 8}), 5400, "intact")

    def test_paired_contrasts(self):
        data = {(w, stage): dict.fromkeys(compare.HEADER[4:], np.zeros(2))
                for w, stage in compare.ORDER}
        data[8, "31_intact"].update(breeders=np.array([9, 0]), gain_repeat=np.array([-4, 0]),
                                    up=np.array([2, 0]), paired=np.array([4, 0]))
        data[8, "31_repeat"]["breeders"] = np.array([3, 5])
        d = compare.effects(data)
        self.assertEqual(len(d), 24)
        np.testing.assert_array_equal(d["w8_t31_breeders_repeat"], [6, -5])
        np.testing.assert_array_equal(d["w8_t31_previous"], [.5, 0])
        np.testing.assert_array_equal(d["w8_t31_intake_repeat"], [-1, 0])
        np.testing.assert_array_equal(d["w6_t31_intake_repeat"], [0, 0])


if __name__ == "__main__":
    unittest.main()
