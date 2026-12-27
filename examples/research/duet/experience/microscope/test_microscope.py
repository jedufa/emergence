"""Small checks for the export format. Full checks run on the replay itself."""
from copy import deepcopy
import gzip
import json
import unittest

if __package__:
    from . import extract
else:
    import extract


class TestMicroscope(unittest.TestCase):
    def setUp(self):
        # Resting parents, newborn, fatal poisoned gather and an eastward wrap.
        self.frame = {
            "tick": 68407, "food": [8] * 1024, "waste": [0] * 1024, "spoiled": [0] * 1024,
            "births": [[7, 9, 2, 3, 5]], "deaths": [[5, 12]], "focus": None,
            "agents": [
                [2, 10, 64, 51, 3, 0, 1, 0, 10, 48, 80, 3],
                [3, 11, 64, 50, 2, 0, 0, 0, 11, 49, 80, 1],
                [4, 31, 58, 5, 2, 2, 0, 0, 0, 56, 90, 2],
                [5, 12, 4, 51, 3, 5, 1, -6, 12, None, 86, 2],
            ],
        }
        self.frame["spoiled"][12] = 1

    def test_receipts(self):
        next_state = extract.transition(self.frame)
        self.assertEqual(next_state, {2: (10, 48, 52, 3), 3: (11, 49, 51, 2),
                                      4: (0, 56, 6, 2), 7: (9, 30, 0, 5)})
        with self.assertRaisesRegex(ValueError, "continuity"):
            extract.transition(self.frame, next_state)

    def test_receipts_reject_changes(self):
        for who, field, value, reason in [(3, 7, 6, "harvest"), (2, 8, 77, "move"),
                                           (0, 9, 49, "accounting"), (1, 0, 2, "resident")]:
            with self.subTest(field=field):
                frame = deepcopy(self.frame)
                frame["agents"][who][field] = value
                with self.assertRaisesRegex(ValueError, reason):
                    extract.transition(frame)

    def test_lossless(self):
        raw, compact = extract.pack(self.frame)
        self.assertLess(len(compact), len(raw))
        self.assertEqual(gzip.decompress(compact), raw)
        self.assertEqual(json.loads(raw), self.frame)

    def test_anchor(self):
        with self.assertRaisesRegex(ValueError, "missing or ambiguous"):
            extract.instrument("", False)


if __name__ == "__main__":
    unittest.main()
