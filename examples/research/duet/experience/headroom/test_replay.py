"""Check both fingerprint formats without running a research origin."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.headroom import (
    analyze as a, register, replay, run, test_headroom, test_register
)


def write_csv(path, rows):
    with path.open("w",newline="") as out:
        csv.writer(out).writerows(rows)


class ReplayTest(unittest.TestCase):
    def test_move(self):
        key = run.SEEDS[0],"move"
        rows = test_headroom.extinct("move")
        expected = replay.receipt(key,rows,[])
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            write_csv(folder/"choices.csv",[a.TRACE])
            source = [r for r in rows if r[2] in ("source","hard")]
            write_csv(folder/"panel.csv",[run.HEADER,*source])
            self.assertEqual(replay.check(folder,expected)["ticks"],"1")
            # A different valid decision count must invalidate the receipt.
            source[0][run.HEADER.index("decisions")] = "255"
            write_csv(folder/"panel.csv",[run.HEADER,*source])
            with self.assertRaisesRegex(ValueError,"differs"):
                replay.check(folder,expected)

    def test_register(self):
        key = run.SEEDS[0],"register"
        rows,ages = test_register.extinct(*key)
        expected = replay.receipt(key,rows,ages)
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            source = [r for r in rows if r[2] in ("source","hard")]
            write_csv(folder/"panel.csv",[register.HEADER,*source])
            write_csv(folder/"ages.csv",[register.TRACE,*ages])
            self.assertEqual(replay.check(folder,expected)["end_active"],"0")
            # Corrupt reference hash, preserving all valid counts.
            expected["trace_sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError,"differs"):
                replay.check(folder,expected)


if __name__=="__main__":
    unittest.main()
