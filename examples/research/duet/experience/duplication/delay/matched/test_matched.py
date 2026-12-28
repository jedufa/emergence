"""Cross-check the registered interaction and reject incomplete or changed evidence."""
import csv
from fractions import Fraction
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.duplication.delay.matched import audit


class SignTests(unittest.TestCase):
    def test_ties_and_reversals(self):
        self.assertEqual(audit.exact([0]*96, True)["p"], 1)
        self.assertFalse(audit.exact([1]*7+[0]*89, True)["passed"])
        self.assertTrue(audit.exact([1]*8+[0]*88, True)["passed"])
        self.assertFalse(audit.exact([-1]*8+[0]*88, True)["passed"])
        self.assertTrue(audit.exact([-1]*8+[0]*88, False)["passed"])

    def test_interaction_counts_one_sign_per_founder(self):
        result = audit.exact([2, -1, 1, 1, 1]+[0]*91, True)
        self.assertEqual((result["positive"], result["negative"], result["tied"]), (4,1,91))
        self.assertEqual(result["p"], 12/32)
        self.assertAlmostEqual(result["difference_pp"], 400/96, places=5)
        self.assertEqual(result["histogram"]["2"], 1)

    def test_no_edit_controls(self):
        # Use the earlier cohorts and a deliberately damaged no-edit record.
        eligible = 0
        for folder in ("data", "energy"):
            rows = audit.a.read(HERE.parent/folder/"main.csv")
            eligible += audit.no_edit_controls(rows)
        self.assertEqual(eligible, 198)
        ordinary, sham, delay = next(rows[i:i+3] for i in range(0, len(rows), 3)
                                     if rows[i+1]["edits"] == 0)
        for arm, field in ((0,"memory_sha256"), (1,"proposals"), (1,"edits"),
                           (2,"edits"), (2,"entry_sha256"), (2,"normal_ticks")):
            triad = [ordinary, sham, delay]
            triad[arm] = dict(triad[arm], **{field:"changed"})
            with self.assertRaisesRegex(ValueError, "no-edit"):
                audit.no_edit_controls(triad)

    def test_resumed_receipt_and_digest(self):
        study = audit.study
        key = study.native.CONTROLS[0]
        row = audit.a.read(study.ARCHIVE/"controls-main.csv")[0]
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)/"-".join(map(str, key))
            folder.mkdir()
            path = folder/"temp"
            study.native.table(path, [row])
            path = path.rename(folder/(study.digest(path)+".csv"))
            self.assertEqual(study.case(None, Path(work), key), row)
            path.write_bytes(path.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError, "receipt drift"):
                study.case(None, Path(work), key)

    def test_replay_deduplicates_and_matches_sensor(self):
        rows = [dict(zip(audit.a.IDS, k), active=0) for k in audit.study.assignments()]
        rows[2]["active"] = rows[11]["active"] = rows[17]["active"] = 1
        self.assertEqual(audit.study.alternate(rows), rows[:6]+[rows[11]])


class Evidence(unittest.TestCase):
    def test_independent_reduction(self):
        # Parse directly. Independently key each cell and compare the within-arm
        # sensor changes. Compute exact tails by adding fair-coin outcomes.
        results = audit.verify()
        with (audit.DATA/"main.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), 576)
        cells = {(int(r["seed"]), r["sensor"], r["arm"]):r for r in records}
        self.assertEqual(len(cells), 576)
        contrasts = {name:[] for name in results["tests"]}
        for i in range(96):
            seed, field = 1687100119+11801*i, 1697100137+11801*i
            alive = {}
            for arm in ("delay","ordinary","sham"):
                for sensor in ("intake","energy"):
                    row = cells[seed, sensor, arm]
                    self.assertEqual(int(row["field"]), field)
                    self.assertEqual(row["period"], "3")
                    alive[arm,sensor] = int(row["normal_active"]) > 0
            delta = {arm:alive[arm,"intake"] - alive[arm,"energy"] for arm in ("delay","ordinary","sham")}
            for arm in ("ordinary", "sham"):
                contrasts["interaction_vs_"+arm].append(delta["delay"] - delta[arm])
                for sensor in ("energy","intake"):
                    contrasts[sensor+"_vs_"+arm].append(alive["delay",sensor] - alive[arm,sensor])
        self.assertEqual(len(contrasts), 6)
        for label, series in contrasts.items():
            dist = [1]
            score = 0
            for value in series:
                if value:
                    score += 1 if value > 0 else -1
                    dist = [a+b for a,b in zip([0]+dist, dist+[0])]
            count = sum(q for i,q in enumerate(dist) if abs(2*i+1-len(dist)) >= abs(score))
            prob = Fraction(count,sum(dist))
            test = results["tests"][label]
            self.assertEqual(test["histogram"], {str(i):series.count(i) for i in range(-2,3)})
            self.assertEqual(test["p"], float(prob))
            self.assertEqual(test["adjusted"], float(min(1,6*prob)))
            self.assertAlmostEqual(test["difference_pp"], 100*sum(series)/96, places=5)
            self.assertEqual(test["passed"], 6*prob < Fraction(1,20) and
                             (score > 0 or label.startswith("energy_")))

    def test_reject_incomplete_or_corrupt_records(self):
        for name in ("main.csv", "alt.csv", "pairs.csv", "identity.json", "summary.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as work:
                root = Path(work)/"data"
                shutil.copytree(audit.DATA, root)
                path = root/name
                if name.endswith(".csv"):
                    lines = path.read_bytes().splitlines(keepends=True)
                    path.write_bytes(b"".join(lines[:-1]))
                else:
                    path.write_text(json.dumps({})+"\n")
                with self.assertRaises(ValueError):
                    audit.verify(root)

    def test_detect_mixed_sensor_or_nonidentical_replay(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)/"panel"
            shutil.copytree(audit.DATA, folder)
            path = folder/"main.csv"
            data = path.read_bytes()
            path.write_bytes(data.replace(b",energy,", b",intake,", 1))
            with self.assertRaisesRegex(ValueError, "incorrect assignment"):
                audit.verify(folder)
            lines = data.splitlines(keepends=True)
            lines[1], lines[2] = lines[2], lines[1]
            path.write_bytes(b"".join(lines))
            with self.assertRaisesRegex(ValueError, "incorrect assignment"):
                audit.verify(folder)
            path.write_bytes(data)
            path = folder/"alt.csv"
            rows = audit.a.read(path)
            rows[0]["memory_sha256"] = "0"*64
            path.unlink()
            audit.study.native.table(path, rows)
            with self.assertRaisesRegex(ValueError, "alternate disagreement"):
                audit.verify(folder)


if __name__ == "__main__":
    unittest.main()
