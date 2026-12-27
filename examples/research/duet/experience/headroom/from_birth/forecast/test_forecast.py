"""Small independent checks on inputs, exact tails, thresholds and scoring."""
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
from pathlib import Path
import sys
import unittest

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parents[6]))
from examples.research.duet.experience.headroom.from_birth.forecast import panel, predict, audit


def prefix():
    records = [",".join(panel.run.HEADER)]
    for i in range(24):
        row = dict.fromkeys(panel.run.HEADER, 0)
        row.update(seed=panel.SEEDS[0], lag=7, arm="move", phase="source", part=i+1,
                   start=i*2400, ticks=2400, active=300, deep=100, probes=200,
                   favors=4 if i >= 21 else 0, avoids=1 if i >= 21 else 200)
        records.append(",".join(str(row[k]) for k in panel.run.HEADER))
    return ("\n".join(records)+"\n").encode()


class Forecast(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(panel.SEEDS), 256)
        self.assertEqual(len(set(panel.SEEDS)), 256)
        self.assertTrue(set(panel.SEEDS).isdisjoint(panel.run.SEEDS + panel.repeat.SEEDS + panel.FUTURES))
        self.assertEqual(panel.CONTROLS, [(k, "move") for k in (3800000047, 3801263343, 3802526639, 3803789935)])
        self.assertEqual([x for chunk in audit.CHUNKS for x in chunk], panel.CASES)
        self.assertEqual(sum(len(panel.run.schedule(arm)) for _, arm in panel.CASES), 10240)

    def test_exact_thresholds_and_empty_counts(self):
        self.assertEqual(predict.flags(0, 0, 0, 0, 0), (0, 0))
        self.assertEqual(predict.flags(4, 1, 200, 1, 3), (1, 1))
        self.assertEqual(predict.flags(1, 4, 200, 171, 512), (0, 1))
        self.assertEqual(predict.flags(4, 1, 201, 170, 512), (0, 0))
        # Near-identical printed percentages on opposite sides of the cutoff.
        self.assertEqual(predict.flags(3000, 0, 200001, 1, 4), (0, 0))
        self.assertEqual(predict.flags(3000, 0, 199999, 1, 4), (1, 0))
        with self.assertRaises(ValueError):
            predict.flags(30, 20, 40, 0, 0)

    def test_prediction_reads_only_mild_rows(self):
        development = prefix()
        src = BytesIO(development + b"\xffNever read the challenge\n")
        row = predict.prediction(panel.SEEDS[0], src)
        self.assertEqual(src.tell(), len(development))
        self.assertEqual(row["development_sha256"], sha256(development).hexdigest())
        self.assertEqual(row["response"], Fraction(3, 200))
        self.assertEqual((row["probes"], row["favors"], row["avoids"]), (600, 12, 3))
        self.assertEqual((row["predict"], row["depth_predict"]), (1, 1))
        for bad in (development[:-1], development.replace(b"source,24,", b"hard,24,"),
                    development.replace(b"source,22,", b"source,23,")):
            with self.assertRaises(ValueError):
                predict.prediction(panel.SEEDS[0], BytesIO(bad))

    def test_joint_endpoint(self):
        for v in product((0, 512), repeat=4):
            scores = audit.endpoints(*v)
            self.assertEqual(scores["intact"], int(v[0] > 0))
            self.assertEqual(scores["specific"], int(v == (512, 512, 0, 512)))

    def test_all_small_fisher_tables(self):
        # Exhaustively place a fixed set of survivors among eight labeled keys.
        for positives in range(9):
            for events in range(9):
                overlaps = [sum(i < positives for i in subset) for subset in combinations(range(8), events)]
                for h in set(overlaps):
                    expected = Fraction(sum(x >= h for x in overlaps), len(overlaps))
                    self.assertEqual(audit.fisher(h, positives-h, events-h, 8-positives-events+h), expected)
        self.assertEqual(audit.fisher(0, 0, 0, 0), 1)
        with self.assertRaises(ValueError):
            audit.fisher(-1, 4, 0, 6)

    def test_decisions_and_descriptive_benchmark(self):
        rows = []
        for i in range(10):
            rows.append({rule+"_"+k: audit.classify(int(i < 5), int((i < 5) == (k == "intact")))
                         for rule in ("response", "depth") for k in ("intact", "specific")})
        first, second = audit.statistics(rows, "response")
        self.assertEqual(first["p"], Fraction(1, 252))
        self.assertEqual(first["adjusted"], Fraction(1, 126))
        self.assertEqual(first["passed"], 1)
        self.assertEqual(second["adjusted"], 1)
        self.assertEqual((second["passed"], second["false_alarms"], second["misses"]), (0, 5, 5))
        for row in audit.statistics(rows, "depth"):
            self.assertTrue({"p", "adjusted", "passed"}.isdisjoint(row))

    def test_degenerate_table(self):
        row = dict(response_intact="miss", response_specific="correct_negative")
        for table in audit.statistics([row]*8, "response"):
            self.assertEqual((table["rate_flagged"], table["adjusted"], table["passed"]), ("", 1, 0))


if __name__ == "__main__":
    unittest.main()
