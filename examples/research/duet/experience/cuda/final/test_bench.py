"""Infrastructure checks only. Uses existing archived rows and synthetic instrumentation."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from final import bench as b


class Device:
    fields = ("temperature.gpu",)
    uuid = "GPU-mock"

    @staticmethod
    def read():
        return {"temperature.gpu": 57, "memory.free": 5100}

    @staticmethod
    def compute_count():
        return 0


class FinalBenchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_inventory_and_plans(self):
        self.assertEqual(b.sources()["reference"]["base"], b.stream.BASE)
        dense = b.diag.cases_for(1638, 16384, 1024, "survivor")
        full = b.diag.cases_for(8192, 57600, 14400, "mixed")
        for plan, width, seeds in [(dense, 1638, 126), (full, 8192, 631)]:
            self.assertEqual(len(set(plan)), width)
            self.assertEqual(len({r.split()[0] for r in plan}), seeds)
        self.assertEqual(full, list(b.mission.panel(631, dry=True))[:8192])
        self.assertFalse({"baseline", "all"} & set(b.VARIANTS))

    def test_campaign_parent_and_defer(self):
        with self.assertRaises(ValueError):
            b.campaign_root(self.root)
        run = self.root / "run"
        run.mkdir()
        state = run / "status.json"
        state.write_text('{"state":"running"}')
        with self.assertRaises(RuntimeError):
            b.campaign_root(self.root)
        state.write_text('{"state":"paused"}')
        self.assertEqual(b.campaign_root(self.root), run)
        self.assertEqual(b.campaign_root(run), run)
        (self.root / "status.json").write_text('{"state":"complete"}')
        with self.assertRaises(ValueError):
            b.campaign_root(self.root)

    def test_resource_extract(self):
        log = self.root / "compile.log"
        log.write_text("ptxas info : Function properties for sprint_advanceILb0E\n"
                       "    8 bytes stack frame, 44 bytes spill stores, 264 bytes spill loads\n"
                       "ptxas info : Used 64 registers, 15984 bytes smem, 99 bytes cmem[0]\n"
                       "ptxas info : Function properties for some_other_kernel\n")
        row, = b.resources(log)
        self.assertEqual([row[k] for k in ("registers", "shared_bytes", "spill_stores",
                                          "spill_loads", "stack_bytes")], [64, 15984, 44, 264, 8])

    def test_accounting_rejects_bad_work_or_vram(self):
        rows = [dict(seed=1, mode=2, prefix=100, dev_ticks=100, entry_hash=5, live_ticks=20)]*3
        weather = 8*4 + 2048*64
        peak = 4*(502300+32768) + weather
        s = dict(executed_ticks=160, development_roots=1, terminal_readbacks=3,
                 extinct_siblings=0, pool_slots=4, pools=1, launches=5, transition_blocks=5,
                 generated_seed_ticks=120, peak_explicit_bytes=peak, available_bytes=5000*b.MIB,
                 reserve_bytes=768*b.MIB, per_slot_extra_bytes=32768, weather_bytes=weather)
        def audit(**kwargs):
            b.diag.save(self.root/"stream.json", dict(s, **kwargs))
            return b.accounting("mock", rows, self.root, 768, 64)
        with patch.dict(b.VARIANTS, mock=("-DSTREAM_WEATHER",)):
            self.assertEqual(audit(), (360, 160, peak))
            for key, value in (("executed_ticks", 360), ("available_bytes", 767*b.MIB),
                               ("weather_bytes", 0), ("peak_explicit_bytes", peak-1),
                               ("per_slot_extra_bytes", 0), ("terminal_readbacks", 2),
                               ("pool_slots", 3.5), ("generated_seed_ticks", 321)):
                with self.assertRaises(ValueError):
                    audit(**{key:value})
            rows[1] = dict(rows[1], entry_hash=6)
            with self.assertRaises(ValueError):
                audit()

    def test_physical_density_counts_each_root_once(self):
        rows = [dict(seed=1, mode=2, prefix=100, dev_ticks=100, dev_decisions=800,
                     dev_births=10, live_ticks=20)]*3
        rows.append(dict(seed=2, mode=2, prefix=100, dev_ticks=100, dev_decisions=400,
                         dev_births=5, live_ticks=10))
        time = {"development_ms": 10, "challenge_ms": 5}
        stats = b.physical_metrics(rows, time, 270)
        self.assertEqual(stats["physical_dev_ticks"], 200)
        self.assertEqual(stats["physical_mean_dev_agents"], 6)
        self.assertEqual(stats["physical_dev_births"], 15)
        self.assertEqual(stats["physical_dev_tps"], 20000)
        self.assertEqual(stats["physical_challenge_tps"], 14000)
        rows[1] = dict(rows[1], dev_births=6)
        with self.assertRaises(ValueError):
            b.physical_metrics(rows, time, 270)

    def test_run_trial_uses_archived_rows_and_pin(self):
        args = SimpleNamespace(variants=["mock"], campaign_root=None, service="", child_timeout=10)
        report = b.Report(self.root, args)
        fake = self.root / "test.bin"
        fake.write_bytes(b"fixture")
        report.data["build"] = dict(binary_sha256={"baseline": b.digest(fake.read_bytes())})
        archive = b.mission.historical()
        cases = [" ".join(x.split()[:7]) for x in archive]
        raw = ("\n".join(archive)+"\n").encode()
        csv = b.backend.HEADER + raw.replace(b" ", b",")
        def fake_child(cmd, folder, request, env, device, args, timeout):
            folder.mkdir()
            (folder/"stdout.txt").write_bytes(raw)
            return 3.5, []
        with patch.object(b.diag, "run_child", fake_child):
            def run(label, expected, pinned):
                return b.run_trial(report, args, Device(), {"baseline": fake}, label,
                                   "baseline", 0, cases, 64, expected, pinned)
            data, record = run("valid", csv, b.digest(csv))
            self.assertEqual(data, csv)
            self.assertEqual(record["logical_ticks"], record["executed_ticks"])
            with self.assertRaises(ValueError):
                run("bad-pin", csv, b.FULL_CSV)
            with self.assertRaises(ValueError):
                run("bad-content", csv+b"x", b.digest(csv))
            self.assertEqual(len(report.data["measurements"]), 1)
            fake.write_bytes(b"changed")
            with self.assertRaises(RuntimeError):
                run("bad-binary", csv, b.digest(csv))
        report.finish("fixture")
        with zipfile.ZipFile(self.root/"diagnostic_return.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(z.namelist(), ["diagnostic.json"])
            self.assertEqual(json.loads(z.read("diagnostic.json"))["pending"], "bad-content")

    def test_selected_before_confirmation(self):
        args = SimpleNamespace(variants=["candidate"], repeats=2)
        report = b.Report(self.root, args)
        report.data["comparisons"]["full"] = [
            dict(variant="all", budget_mib=768, samples_s=[9.5,9.6]),
            dict(variant="all", budget_mib=1536, samples_s=[9.7,9.8]),
            dict(variant="candidate", budget_mib=1536, samples_s=[10,10],
                                      paired_vs_all=[.95,.96], median_vs_all=.955,
                                      paired_vs_baseline=[8.5,8.6])]
        old = {c.split()[0] for c in b.diag.cases_for(8192,57600,14400,"mixed")}
        def trial(label, name, cap, cases, k, oracle, pinned):
            self.assertEqual(len(cases),8190)
            self.assertTrue(old.isdisjoint({c.split()[0] for c in cases}))
            self.assertEqual(report.data["selected_before_confirmation"]["variant"],"candidate")
            return b"fixture", dict(seconds=9 if name=="candidate" else 10, executed_tps=5,
                                    logical_tps=12,peak_explicit_bytes=1024)
        b.confirm(trial, report, args)
        self.assertFalse(report.data["assessment"]["faster_every_pair"])
        self.assertFalse(report.data["assessment"]["full_10x_every_pair"])
        self.assertAlmostEqual(report.data["assessment"]["paired_vs_tuned_all"][0], .95)
        self.assertAlmostEqual(report.data["assessment"]["paired_vs_same_budget_all"][0], .97)

    def test_leaders_use_runtime_blocks_not_labels(self):
        names = ["four", "vector4", "local4", "frame", "vector2"]
        report = b.Report(self.root, SimpleNamespace(variants=names))
        report.data["comparisons"]["dense"] = [dict(variant=n) for n in ["all", *names]]
        report.data["measurements"] = [
            dict(variant=n, label="dense-r0-"+n+"-768m", stream=dict(development_blocks_per_sm=v))
            for n,v in zip(names,[3,4,4,2,2])]
        self.assertEqual(b.residency_leaders(report), {"2":"frame", "3":"four", "4":"vector4"})
        report.data["measurements"].append(dict(variant="frame",label="dense-r1-frame-768m",
                                                stream=dict(development_blocks_per_sm=3)))
        with self.assertRaises(ValueError):
            b.residency_leaders(report)

    def test_dense_profile_labels(self):
        for bit in (0,1):
            for name in (f"void <unnamed>::sprint_advance<(bool){bit}>(unsigned char *)",
                         f"_ZN...14sprint_advanceILb{bit}EEEvPh",
                         f"void sprint_advance<{str(bool(bit)).lower()}>()"):
                self.assertTrue(b.matching_kernel(name,bit))
                self.assertFalse(b.matching_kernel(name,1-bit))
            self.assertFalse(b.matching_kernel("forecast",bit))

    def test_profile_only_absent_sidecar(self):
        report = b.Report(self.root, SimpleNamespace(variants=["four"]))
        record = dict(label="dense-r0-four-768m", variant="four", budget_mib=768, k=64,
                      plan_sha256="plan", output_sha256="out", stream={"pools": 1})
        report.data["measurements"].append(record)
        info = b.profile_accounting(report, "four", [], self.root, "plan", "out")
        self.assertTrue(info["stats_unavailable"])
        self.assertFalse(info["pool_count_verified"])
        self.assertIsNone(info["pool_count"])
        self.assertEqual(info["inferred_pool_count"], 1)
        self.assertEqual(info["inferred_from"], record["label"])
        for name, plan, output in (("all", "plan", "out"), ("four", "other", "out"),
                                   ("four", "plan", "changed")):
            info = b.profile_accounting(report, name, [], self.root, plan, output)
            self.assertNotIn("inferred_pool_count", info)
        # Missing stats are still fatal for unprofiled measurements.
        with self.assertRaises(FileNotFoundError):
            b.accounting("four", [], self.root, 768, 64)
        # Missing and corrupt stats are distinct even in the profile path.
        sidecar = self.root / "stream.json"
        sidecar.write_text("{")
        with self.assertRaises(ValueError):
            b.profile_accounting(report, "four", [], self.root, "plan", "out")
        with patch.object(b, "accounting") as audit:
            sidecar.write_text('{"pools": 2}')
            with self.assertRaises(RuntimeError):
                b.profile_accounting(report, "four", [], self.root, "plan", "out")
            sidecar.write_text('{"pools": 1}')
            info = b.profile_accounting(report, "four", [], self.root, "plan", "out")
            self.assertEqual(audit.call_count, 2)
            self.assertTrue(info["pool_count_verified"])
            self.assertEqual(info["pool_count"], 1)

    def test_cli_no_ncu(self):
        report=b.Report(self.root,SimpleNamespace(variants=["four"]))
        with patch("shutil.which",return_value=None):
            b.profiles(report,None,None,None)
        self.assertEqual(report.data["dense_profile"]["status"],"ncu_unavailable")

    def test_screen_selects_and_retains_all(self):
        args = SimpleNamespace(variants=["slow", "fast", "other"], finalists=2,
                               repeats=2, budgets=[768, 1536], screen_only=False, fresh_baseline=True)
        report = b.Report(self.root, args)
        order = []
        def run(label, name, cap, cases, k, oracle=None, pinned=None):
            order.append(label)
            if label.startswith("full"):
                self.assertEqual(pinned, b.FULL_CSV)
                self.assertEqual(len(cases), 8192)
            elapsed = {"baseline":100, "all":10, "slow":15, "fast":8, "other":11}[name]
            if cap == 1536:
                elapsed -= 1
            if label.startswith("full") and name == "all":
                elapsed = 6
            return b"fixture", dict(seconds=elapsed, executed_tps=5, logical_tps=12,
                                    peak_explicit_bytes=1024)
        b.experiment(run, report, args)
        self.assertEqual(report.data["finalists"], ["fast", "other"])
        self.assertEqual(report.data["winner"]["variant"], "all")
        self.assertEqual(report.data["winner"]["paired_vs_baseline"], [100/6]*2)
        forward = [x.split("r0-")[1] for x in order if x.startswith("full-r0-")]
        reverse = [x.split("r1-")[1] for x in order if x.startswith("full-r1-")]
        self.assertEqual(forward, reverse[::-1])
        self.assertEqual(forward, ["all-768m", "fast-768m", "other-768m", "fast-1536m", "all-1536m", "baseline-0m"])


if __name__ == "__main__":
    unittest.main()
