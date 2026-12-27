"""Check the edit itself and reject incomplete or duplicated measurements."""
import csv
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.relay.study import HERE, KEYS, seven


class RelayTest(unittest.TestCase):
    def test_edit(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work)/"check"
            subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                            "-DDUET_UNITS=2", HERE/"check.cpp", "-o", exe], check=True)
            subprocess.run([exe], check=True)

    def test_measurement_integrity(self):
        # A constructed extinction on the first step, with no later activity.
        key = KEYS[0]
        rows = []
        for phase, part in seven.schedule(12, False):
            row = dict.fromkeys(seven.HEADER, 0)
            row.update(seed=key[0], cap=12, phase=phase, part=part, start=int(bool(rows)))
            if not rows:
                row.update(ticks=1, decisions=256)
            rows.append(list(row.values()))
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"out.csv"

            def decode(data):
                with path.open("w", newline="") as stream:
                    csv.writer(stream).writerows([seven.HEADER, *data])
                return dict(seven.decode(path, [key]))
            self.assertEqual(len(decode(rows)[key]), 44)
            for bad in (rows[:-1], rows+[rows[-1]], rows[:-1]+[rows[-2]]):
                with self.assertRaises(ValueError):
                    decode(bad)


if __name__ == "__main__":
    unittest.main()
