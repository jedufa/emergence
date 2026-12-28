"""Offline design and reduction tests; no CUDA or simulations."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import run


def synthetic(wave, stage, n):
    for line in run.cases(wave, stage, n):
        row = dict.fromkeys(run.COLUMNS, 0)
        row.update(zip(run.backend.INPUT, map(int, line.split())))
        row.update(dev_ticks=row["prefix"], entry_hash=row["seed"]+row["mode"],
                   entry_active=8, width=24, deep=8, marks=3, carriers=2,
                   active=int(row["mode"] == 1 and row["intervention"] == 0))
        yield row


def emit(root, rr):
    folder = root/"chunks"/"000000000000-test"
    folder.mkdir(parents=True)
    with (folder/"results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, run.COLUMNS)
        writer.writeheader()
        writer.writerows(rr)


class Tests(unittest.TestCase):
    def test_design(self):
        for stage in run.STAGES:
            r = list(run.cases(0, stage, 2))
            self.assertEqual(len(r), 2*run.WIDTH[stage])
            self.assertEqual(len(set(r)), len(r))
            self.assertEqual({int(x.split()[5]) for x in r}, {run.PREFIX[stage]})
            self.assertFalse(set(r) & set(run.cases(1, stage, 2)))
        self.assertEqual(sum(run.WIDTH.values()), 94)
        self.assertEqual(set(run.order(2)), set(run.STAGES))

    def test_partial_and_pairs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            emit(root, list(synthetic(0, "B", 2))[:-1])
            r = run.analyze(root, 0, "B")
            self.assertEqual(r["founders"], 1)
            self.assertEqual(r["paired"]["robust copy vs blank"]["gain"], 1)
            self.assertEqual(r["paired"]["(1, 0, 4, 2) vs intact"]["loss"], 1)
            self.assertEqual(len(r["replay_candidates"]), 1)

    def test_fork_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rr = list(synthetic(0, "B", 1))
            rr[1]["entry_hash"] += 1
            emit(root, rr)
            with self.assertRaisesRegex(ValueError, "fork differs"):
                run.analyze(root, 0, "B")

    def test_law_interaction(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            emit(root, synthetic(0, "C", 1))
            r = run.analyze(root, 0, "C")
            self.assertEqual(r["paired"]["mode 1, law 4: lag interaction"]["0"], 1)

    def test_maturation(self):
        with tempfile.TemporaryDirectory() as td, patch.object(run, "N", 1):
            root = Path(td)
            for s in run.STAGES[:3]:
                emit(root/s/"run", synthetic(0, s, 1))
            r = run.maturation(root, 0)
            self.assertEqual(r["(1, 0, 0, 0): 57600 vs 14400"]["both"], 1)

    def test_plan_cannot_change(self):
        with tempfile.TemporaryDirectory() as td, patch.object(run, "N", 1):
            # cases() default was captured at import, so use a tiny fixture.
            p = Path(td)/"plan.txt"
            with patch.object(run, "plan_bytes", return_value=b"fixed\n"):
                run.ensure_plan(p, 0, "A14")
                run.ensure_plan(p, 0, "A14")
                p.write_bytes(b"changed\n")
                with self.assertRaisesRegex(ValueError, "plan changed"):
                    run.ensure_plan(p, 0, "A14")


    def test_scheduler_and_audit(self):
        # Exercise the actual outer CLI and durable reports without invoking
        # any simulator, compiler, GPU, or production worker.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)/"campaign"
            gpu = dict(uuid="GPU-test", compute_cap="7.5")
            def fake_child(root, args, deadline, logfile, lock):
                child = Path(args[args.index("--root")+1])
                stage = child.parent.name
                wave = int(child.parent.parent.name.split("-")[-1])
                (child/"inputs").mkdir(parents=True)
                (child/"inputs/plan.txt").write_bytes((child.parent/"plan.txt").read_bytes())
                emit(child, synthetic(wave, stage, 1))
            def fake_verify(child):
                n = len(list(run.rows(child)))
                return dict(completed=n, total=run.WIDTH[child.parent.name],
                            physical_world_ticks=n*10, logical_world_ticks=n*20)
            argv = ["run.py", "--root", str(root), "--hours", "1"]
            with (patch.object(run, "N", 1), patch.object(run, "ROUNDS", 1),
                  patch.object(run, "reserve_check"), patch.object(run.backend, "_select", return_value=gpu),
                  patch.object(run.production, "source_id", return_value="fake-source"),
                  patch.object(run.campaign, "commit_id", return_value="fake-commit"),
                  patch.object(run.subprocess, "run"), patch.object(run.signal, "signal"),
                  patch.object(run.shutil, "disk_usage", return_value=type("Disk", (), {"free": 30*1024**3})()),
                  patch.object(run, "run_child", side_effect=fake_child) as child,
                  patch.object(run, "verify", side_effect=fake_verify)):
                with patch.object(run.sys, "argv", argv):
                    run.main()
                self.assertEqual(child.call_count, 5)
                first = run.read(root/"summary.json")
                self.assertEqual(first["committed_rows"], 94)
                self.assertEqual(first["complete_waves"], 1)
                with patch.object(run.sys, "argv", argv+["--resume"]):
                    run.main()
                self.assertEqual(child.call_count, 5)
                with patch.object(run.sys, "argv", argv+["--audit"]), patch("builtins.print"):
                    run.main()
                self.assertEqual(first, run.read(root/"summary.json"))


if __name__ == "__main__":
    unittest.main()
