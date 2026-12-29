"""Synthetic CSV checks. No simulator, real assignments or outcomes."""
import csv
from pathlib import Path
import tempfile
import unittest

from . import review as r


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        spec = dict(name="fixture", backend="cpu", founders=8, first=1, stride=1, field_first=101,
                    arms=list(r.ARMS), contrasts=[["combined", "baseline"]])
        for name, blob in r.assist.artifacts(spec).items():
            (root / name).write_bytes(blob)
        self.plan, self.results = root / "assignments.csv", root / "results.csv"
        self.rows = [dict(dict.fromkeys(r.COUNTS, 0), seed=s, arm=a, field=s+100,
                          ticks=50, decisions=500, other="ignored")
                     for s in range(1, 9) for a in r.ARMS]

    def read(self, rows):
        with self.results.open("w", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=rows[0].keys())
            out.writeheader()
            out.writerows(rows)
        return r.review(self.plan, self.results)

    def test_exact_sign_and_misses(self):
        for row in self.rows:
            if row["arm"] == "combined":
                row.update(active=1, ticks=72000, decisions=75000, births=1000)
        report = self.read(self.rows)
        self.assertEqual(report["survival_contrasts"][0]["p"], "0.0078125")
        self.assertEqual(report["baseline_predicts_combined"]["misses"], list(range(1, 9)))
        self.assertEqual(report["followup"][0]["reason"], "missed survivor")
        self.assertEqual(self.read(self.rows[::-1])["followup"], report["followup"])

    def test_losses_and_early_stops(self):
        self.rows[-1].update(births=40)
        case, audit = self.read(self.rows)["followup"]
        self.assertEqual(case["seed"], 8)
        self.assertNotEqual(case["seed"], audit["seed"])
        self.assertIn(audit["blind_rank"], (1, 2))
        self.rows[0].update(ticks=200)
        self.assertEqual(self.read(self.rows)["followup"][0]["seed"], 1)
        self.rows[0].update(active=1, ticks=72000, decisions=72000)
        self.assertEqual(self.read(self.rows)["followup"][0]["reason"], "unexpected loss")

    def test_invalid_assignment_or_counters(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                self.read(rows)
        for key in ("field", "active", "returns", "avoids", "different", "probes"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read([{**self.rows[0], key: 501}, *self.rows[1:]])
        self.plan.write_text("changed")
        with self.assertRaises(ValueError):
            self.read(self.rows)
