"""Small checks against the archived witness. No additional origin is run."""
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import score, transmit  # noqa: E402
sys.path.pop(0)


class LineageTest(unittest.TestCase):
    def setUp(self):
        data = json.loads((HERE / "witness.json").read_text())
        self.d, self.copies = data["decision"], data["copies"]

    def test_blank_extension(self):
        p = dict(width=1, loci="0 0 1 0 0 0 0 0 0 0")
        chosen, edits, width, bases = transmit(p, 3154, 7774, 0)
        self.assertEqual((chosen, edits, width), (1, [], 2))
        self.assertEqual(bases, p["loci"] + " 0"*12)

    def test_new_unit_activates_later(self):
        p = dict(width=3, loci="0 0 1" + " 0"*32 + " 1")
        picked, edits, width, bases = transmit(p, 4319, 10113, 0)
        self.assertEqual((picked, edits, width), (1, ["22:0>-1"], 3))
        self.assertEqual(bases.split()[22], "-1")

    def test_point_edit_before_truncation(self):
        # The real 6-to-5 deletion in UID 133411 used this draw. Synthetic
        # input isolates the changed addresses before truncation to 70 loci.
        p = dict(width=6, loci=" ".join(["0"]*90))
        _, edits, width, bases = transmit(p, 46342, 133411, 0)
        self.assertEqual((width, len(bases.split())), (5, 70))
        self.assertIn("83:0>-1", edits)

    def test_held_inputs_and_switch(self):
        result = score(self.d, self.copies)
        a, b = result["actual"], result["changed"]
        self.assertEqual(a["readings"], [156, 161, 161, 166, 166])
        self.assertEqual(b["readings"], [156, 161, 173, 166, 166])
        self.assertEqual(a["totals"], [-154, -1406, -1409, -2387, -823, -10, -2257])
        self.assertEqual(b["totals"], [998, -1790, -1409, -2387, -55, -970, -2257])
        self.assertEqual((a["action"], b["action"]), (5, 0))

    def test_wrong_score_rejected(self):
        self.d["actual"]["bonus"][5] += 1
        with self.assertRaisesRegex(ValueError, "decision mismatch"):
            score(self.d, self.copies)

    def test_wrong_history_rejected(self):
        self.d["balances"][-3] += 1
        with self.assertRaisesRegex(ValueError, "unmatched harvest"):
            score(self.d, self.copies)


if __name__ == "__main__":
    unittest.main()
