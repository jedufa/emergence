"""Crossed price checks without running a simulation or using any new challenges."""
import csv
from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parents[7]))
from examples.research.duet.experience.headroom.from_birth.transfer.switch import audit, run


def example(seed, price, active):
    actions = "5"*active + "."*(512-active)
    old = "1"*active + "."*(512-active)
    new = "0"*active + "."*(512-active)
    return (",".join((str(seed), str(run.PRICES[price]), actions, actions, actions, old, new))+"\n").encode()


class PriceSwitch(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(run.SEEDS, [3920000071+19763*i for i in range(0, 256, 4)])
        self.assertEqual(len(set(run.CASES)), 128)
        self.assertEqual(list(audit.CODES.values()), ["cc", "cs", "sc", "ss"])

    def test_slot_coverage_and_fee_nesting(self):
        for active in (0, 1, 512):
            audit.first_step(example(1, "cheap", active), 1, "cheap", active)
        line = example(1, "cheap", 1)
        for body in (line[:-2], line.replace(b",5", b",4", 1), line.replace(b",1.", b",.."),
                     line.replace(b",0.", b",2.")):
            with self.assertRaises(ValueError):
                audit.first_step(body, 1, "cheap", 1)
        fields = line.rstrip().split(b",")
        fields[-2], fields[-1] = fields[-1], fields[-2]
        with self.assertRaises(ValueError):
            audit.first_step(b",".join(fields)+b"\n", 1, "cheap", 1)
        with self.assertRaises(ValueError):
            audit.first_step(line, 1, "cheap", 0)

    def test_vary_exactly_one_price(self):
        data = {(s, dev, shock): dict(hard=int(dev == "cheap"), intact=int(dev == "cheap"),
                                      ticks=2 if shock == "cheap" else 3)
                for s in run.SEEDS for dev, shock in audit.DESIGNS}
        rows = list(audit.differences(data))
        tests = list(audit.paired(rows))
        self.assertEqual(len(tests), 8)
        for row in tests:
            positive = (row["varying"], row["metric"]) == ("development", "intact")
            negative = (row["varying"], row["metric"]) == ("challenge", "ticks")
            self.assertEqual(row["passed"], positive)
            self.assertEqual(row["wins"], 64*positive)
            self.assertEqual(row["losses"], 64*negative)
            self.assertEqual(row["adjusted"], Fraction(16, 2**64) if positive or negative else 1)
        self.assertEqual([x for x in audit.patterns(data) if x["origins"]],
                         [dict(cc=1, cs=1, sc=0, ss=0, origins=64)])

    def test_synthetic_round_trip_and_drift(self):
        old = run.panel.previous
        first = old.SEEDS[0]
        body = (old.HERE/"data"/"windows_0.csv").read_bytes().splitlines(keepends=True)[1:41]
        alive = int(body[23].split(b",")[run.panel.run.HEADER.index("active")])
        cases = [(first, price) for price in run.PRICES]
        with tempfile.TemporaryDirectory() as work, patch.object(run, "SEEDS", [first]), \
                patch.object(run, "CASES", cases), patch.object(run.panel, "ARMS", {p: [first] for p in run.PRICES}):
            root = Path(work)
            main, raw, out = root/"main", root/"raw", root/"data"
            raw.mkdir()
            for seed, price in cases:
                (main/price).mkdir(parents=True)
                (main/price/"windows_0.csv").write_bytes(audit.HEADER+b"".join(body))
                probe = example(seed, price, alive)
                start = body[:24] + [probe] + 2*body[24:]
                (raw/run.name(seed, price)).write_bytes(b"".join(start))
            audit.build(out, raw, main)
            audit.verify(out, raw, main, verbose=False)
            with (out/"tests.csv").open(newline="") as src:
                self.assertEqual([x["ties"] for x in csv.DictReader(src)], ["1"]*8)
            start[25] = start[27]
            with self.assertRaises(ValueError):
                audit.parse(b"".join(start), first, "standard", body)


if __name__ == "__main__":
    unittest.main()
