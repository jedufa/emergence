"""Synthetic exclusion checks. No new history or outcome file is opened."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parents[6]))
from examples.research.duet.experience.headroom.from_birth.transfer import sensitivity as s


def fixture(path, keys):
    # The omitted key is the sole response miss and sole depth hit.
    return {k: dict(response=k != s.OMIT, depth=k == s.OMIT, depth_rate=Fraction(k == s.OMIT),
                    intact=True, specific=False, prefix=str(k), ticks=14400) for k in keys}


class HistoricalKey(unittest.TestCase):
    def test_schedule(self):
        s.schedule()
        self.assertEqual(len(s.PAIRS), 63)
        self.assertEqual(set(s.raw.PAIRS)-set(s.PAIRS), {3920000071})
        with self.assertRaises(ValueError):
            s.without({42: {}})

    def test_one_key_per_price(self):
        with patch.object(s.raw, "window_table", fixture):
            pop = s.raw_cases(Path("."))
            self.assertEqual([len(g) for g in pop.values()], [255, 63])
            scores = list(s.errors(pop))
            self.assertEqual([scores[i]["hits"] for i in (0, 4)], [255, 63])
            self.assertEqual([scores[i]["misses"] for i in (0, 4)], [0, 0])
            self.assertEqual([x["p"] for x in s.fisher(scores)], [1, 1])
            rows = list(s.paired(pop))
            self.assertEqual([x["n"] for x in rows], [255, 255, 63, 63])
            self.assertEqual([x["wins"] for x in rows], [255, 0, 0, 0])
            self.assertEqual([x["passed"] for x in rows], [1, 0, 0, 0])
            self.assertEqual(rows[0]["adjusted"], Fraction(12, 2**255))
            crossed = list(s.crossed(pop, Path(".")))
            self.assertEqual([x["ties"] for x in crossed], [63]*8)
            self.assertEqual([x["p"] for x in crossed], [1]*8)


if __name__ == "__main__":
    unittest.main()
