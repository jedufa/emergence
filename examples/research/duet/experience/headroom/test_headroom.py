"""Tests for the option to shift an output and for the paired evidence."""
from copy import deepcopy
import csv
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.headroom import analyze as a, lineage, run


def extinct(arm):
    rows = []
    for phase, part in run.schedule(arm):
        row = dict.fromkeys(run.HEADER, 0)
        row.update(seed=run.SEEDS[0], arm=arm, phase=phase, part=part, start=int(bool(rows)))
        if not rows:
            row.update(ticks=1,decisions=256)
        rows.append(list(map(str,row.values())))
    return rows


class GrowthTest(unittest.TestCase):
    def test_operator(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work)/"check"
            subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                            "-O2", run.HERE/"check.cpp", "-o", exe], check=True)
            folder = Path(work)
            raw = folder/"actions"
            subprocess.run([exe, folder/"agents.csv", raw], check=True)
            t = run.validate((run.SEEDS[0], "move"), extinct("move"))
            t["source",24].update(active=256,power=78,deep=6,wide=6,births=13,moved=11)
            with raw.open("rb") as src:
                lineage.reduce_case(t,folder,folder,src)
            with (folder/"tables.csv").open(newline="") as src:
                self.assertEqual(len(list(csv.DictReader(src))), 13*3)
            with (folder/"population.csv").open(newline="") as src:
                totals = next(csv.DictReader(src))
            self.assertEqual(totals["eligible"],"13")
            self.assertEqual(totals["marked_copies"],"11")

    def test_panel(self):
        self.assertEqual(len(set(run.CASES)), 192)
        for arm in run.ARMS:
            key = run.SEEDS[0], arm
            rows = extinct(arm)
            t = run.validate(key, rows)
            summary = a.source(t)
            self.assertEqual(summary["response"], 0)
            self.assertEqual(summary["target"], None if arm=="six" else 0)
            for bad in (rows[:-1], [rows[1], *rows[1:]], rows+[rows[-1]]):
                with self.assertRaises(ValueError):
                    run.validate(key, bad)
            for field in ("moved","proposals","point_changes","applied","different"):
                bad = deepcopy(rows)
                bad[0][run.HEADER.index(field)] = "1"
                with self.assertRaises(ValueError):
                    run.validate(key, bad)

    def test_panel_rows_exhaustive(self):
        key = run.SEEDS[0], "move"
        rows = [run.HEADER, *extinct("move")]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"panel.csv"
            with path.open("w", newline="") as out:
                csv.writer(out).writerows(rows)
            self.assertEqual(list(a.read(path,[key])), [key])
            with path.open("a", newline="") as out:
                csv.writer(out).writerows(rows[1:])
            with self.assertRaisesRegex(ValueError, "extra measurements"):
                a.read(path,[key])
            with self.assertRaisesRegex(ValueError, "duplicate case"):
                a.read(path, [key,key])

    def test_no_seventh_reading_at_six(self):
        rows = extinct("six")
        for field in ("checks","probes","favors","different"):
            rows[0][run.HEADER.index(field)] = "1"
        with self.assertRaisesRegex(ValueError, "decision count"):
            run.validate((run.SEEDS[0], "six"), rows)

    def test_selected_and_correction(self):
        values = {(s,k):dict(hard=0, repeat=0, zero=0, target=0, recent=0,
                              older=0, depth=0, response=0) for s,k in run.CASES}
        self.assertEqual(a.selected(values), (run.SEEDS[0], "move"))
        for seed in run.SEEDS[1:10]:
            values[seed,"move"].update(hard=1,depth=Fraction(1,3),response=Fraction(-1,4))
        self.assertEqual(a.selected(values), (run.SEEDS[1], "move"))
        table = list(a.contrasts(values))
        self.assertEqual(len(table), 10)
        self.assertEqual(table[0]["adjusted"], Fraction(20,512))
        self.assertEqual(table[4]["losses"], 9)
        self.assertEqual(table[9]["ties"], 48)
        self.assertEqual(table[9]["adjusted"], 1)

    def test_trace_distinguishes_sign_direction(self):
        key = run.SEEDS[0], "move"
        t = run.validate(key,extinct("move"))
        t["source",24].update(active=2,power=14,deep=2,wide=2)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"choices.csv"

            def store(rows):
                with path.open("w",newline="") as out:
                    csv.writer(out).writerows([a.TRACE, *rows])
                return list(a.choices(path,t))

            # Young and old animals both enter the census, only old enter every comparison.
            young = [1,8,7,7,0] + [0,-1]*12
            agent = [2,12,7,7,5] + [1,5]*12
            agent[5+6*2:5+7*2] = [-1,0]
            table = store([young,agent])
            self.assertEqual(table[6]["avoids"], 1)
            self.assertEqual(table[6]["response"], -1)
            self.assertTrue(all(v["eligible"]==1 for v in table))
            agent[-1] = 0
            with self.assertRaisesRegex(ValueError, "lag cannot reach motor"):
                store([young,agent])


if __name__ == "__main__":
    unittest.main()
