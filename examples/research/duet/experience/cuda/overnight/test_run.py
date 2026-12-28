"""Offline design and reduction tests; no CUDA or simulations."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
if __package__:
    from . import run
else:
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


    def test_orphan_audit_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root/"wave-000/B"
            folder.mkdir(parents=True)
            run.save(folder/"report.json", dict(wave=0, stage="B",
                     analysis=dict(founders=run.N, arms={}, paired={}),
                     verification=dict(completed=run.N*36, physical_world_ticks=20,
                                       logical_world_ticks=40)))
            for audit in (True, False):
                with self.assertRaisesRegex(ValueError, "orphan"):
                    run.summarize(root, audit=audit)
            self.assertFalse((root/"summary.json").exists())

    def test_missing_stage_and_tail(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/"wave-000/B/run/inputs").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "missing prior"):
                run.stage_inventory(root)
            missing = root/"other"
            missing.mkdir()
            run.save(missing/"summary.json", dict(committed_rows=1, complete_stages=[]))
            with self.assertRaisesRegex(ValueError, "previously reported"):
                run.summarize(missing, audit=True)

    def test_audit_legacy_only_for_known_design(self):
        with tempfile.TemporaryDirectory() as td:
            manifest = Path(td)/"manifest.json"
            old = run.freeze()
            old["design"] = "83c38a53e62f22671184c6a64873c8c73cb9057bb933eb4a8a19896de67a32e9"
            run.save(manifest, dict(design=old))
            run.audit_design(manifest)
            for known in ("7881dea84872fae410fc30e7282ef66d326d3bb0b3d0283be7406829c728d8b1",
                          "8e91cc7ec464e39d025ed9d277940d713feadd910d07d2aece977d2b1d0f4dc6"):
                old["design"] = known
                run.save(manifest, dict(design=old), replace=True)
                run.audit_design(manifest)
            old["source"] = "changed"
            run.save(manifest, dict(design=old), replace=True)
            with self.assertRaisesRegex(ValueError, "changed"):
                run.audit_design(manifest)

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
                # The audit never trusts a cached comparison or stage tally.
                cache = root/"wave-000/maturation.json"
                cache.write_bytes(b"corrupt")
                report = root/"wave-000/B/report.json"
                report.write_bytes(b"stale")
                self.assertEqual(first, run.summarize(root, audit=True))
                self.assertEqual(cache.read_bytes(), b"corrupt")
                self.assertEqual(report.read_bytes(), b"stale")




class AssignmentAmendmentTests(unittest.TestCase):
    def setUp(self):
        run._set_assignment()
        self.addCleanup(run._set_assignment)

    def test_alignment_and_restoration(self):
        amend = run.amend
        first = [base for base in amend.BANDS]
        blocked = first + [b + amend.SPAN - 1 for b in first] + [first[4] + amend.SPAN]
        inv = {"identifiers": list(reversed(blocked))}
        with patch.object(amend, "public", return_value=set()), tempfile.TemporaryDirectory() as work:
            with self.assertRaisesRegex(ValueError, "overlaps"):
                run.reserve_check(inv)
            inv[amend.KEY] = amend.recipe(set(blocked))
            run.reserve_check(inv)
            self.assertEqual(len(run._REMAP), 12)
            self.assertEqual(run.resolve(first[4]), first[4]+amend.SPAN+1)
            for wave in (0, run.ROUNDS-1):
                for stage in run.STAGES:
                    if wave == 0:
                        rows = list(run.cases(wave, stage, 2))
                    else:
                        rows = list(run.cases(wave, stage))[-run.WIDTH[stage]:]
                    self.assertEqual(len(rows), len(set(rows)))
                    self.assertTrue(set(blocked).isdisjoint(
                        int(r.split()[i]) for r in rows for i in (0,4)))
            for stage in run.STAGES[:3]:
                self.assertEqual(int(next(run.cases(0, stage)).split()[0]), first[0]+amend.SPAN)
            self.assertEqual(run.resolve(first[0]+1), first[0]+1)
            self.assertEqual({run.arm(r, "B")[-1] for r in synthetic(0, "B", 2)}, {0, 1, 2})
            before = list(run.cases(0, "B", 2))
            manifest = Path(work)/"manifest.json"
            design = run.freeze()
            run.save(manifest, {"design": design})
            run._set_assignment()
            self.assertNotEqual(before, list(run.cases(0, "B", 2)))
            run.audit_design(manifest)
            self.assertEqual(before, list(run.cases(0, "B", 2)))
            run.save(Path(work)/"design.json", design)
            run.require_design(Path(work)/"design.json")
            design["amendment_sha256"] = "0"*64
            run.save(manifest, {"design": design}, replace=True)
            with self.assertRaisesRegex(ValueError, "changed"):
                run.audit_design(manifest)
            self.assertFalse(run._REMAP)

    def test_guard_drift(self):
        a = run.amend
        seed = a.BANDS[0]
        inventory = {"identifiers": [seed], a.KEY: a.recipe({seed})}
        with patch.object(a, "public", return_value=set()):
            run.reserve_check(inventory)
            self.assertEqual(run.resolve(seed), seed+a.SPAN)
            inventory["identifiers"].append(seed+a.SPAN)
            with self.assertRaisesRegex(ValueError, "stale"):
                run.reserve_check(inventory)
            self.assertEqual(run.resolve(seed), seed)
            inventory["identifiers"].pop()
            inventory[a.KEY]["pairs"][0][1] += 1
            with self.assertRaisesRegex(ValueError, "stale"):
                run.reserve_check(inventory)
        with patch.object(a, "public", return_value={seed+5}):
            with self.assertRaisesRegex(ValueError, "stale"):
                run.reserve_check(inventory)

    def test_invalid_assignments(self):
        a = run.amend
        b = a.BANDS[0]
        for pairs in ([[b,b]], [[b,b+a.SPAN+a.EXTRA]], [[b,b+a.SPAN],[b+1,b+a.SPAN]],
                      [[b,b+a.SPAN],[b,b+a.SPAN+1]], [[b,a.BANDS[1]+a.SPAN]], [[b,True]]):
            recipe = a.recipe({b})
            recipe["pairs"] = pairs
            with self.assertRaises(ValueError):
                a.validate_frozen(recipe)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            a.recipe({b, *range(b+a.SPAN, b+a.SPAN+a.EXTRA)})

    def test_private_input_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"inventory.json"
            for data in ('{}', '{"identifiers": [true]}', '{"identifiers":[-1]}',
                         '{"identifiers":["1900000000"]}', '{"identifiers":[4294967296]}',
                         '{"identifiers": [], "identifiers": []}'):
                file.write_text(data)
                with self.assertRaises(ValueError):
                    run.amend.read(file)


if __name__ == "__main__":
    unittest.main()
