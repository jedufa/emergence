"""Offline assignment and analysis tests, including the public Duet audit."""
import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.assist import research as study


class Research(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.registry = self.root / "registry"
        self.spec = self.root / "spec.json"
        self.results = self.root / "results.csv"
        self.design = dict(name="pilot", backend="cpu", first=1200000001, stride=1009, founders=3,
                           arms=["copy", "sham", "delay"], contrasts=[["copy","sham"], ["delay","sham"]])
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument("--full", action="store_true")
        study.register(self.parser.add_subparsers(required=True))

    def command(self, *argv):
        args = self.parser.parse_args(list(map(str, argv)))
        return args.handler(args)

    def plan(self, *flags, **changes):
        self.spec.write_text(json.dumps({**self.design, **changes}))
        return self.command("experiment", self.spec, "--registry", self.registry, *flags)

    def analyze(self):
        return self.command("--full", "analyze", "--plan", self.registry/"pilot", "--results", self.results)

    def test_published(self):
        r = self.command("--full", "analyze", "--published", "outcomes/polarity_vs_energy")
        self.assertEqual((r["assigned"],r["wins"],r["losses"],r["ties"]), (192,36,0,156))
        self.assertEqual((r["left_survived"],r["right_survived"]), (37,1))
        self.assertAlmostEqual(r["across_32"], 32*2**-35, places=14)
        self.assertEqual(len(r["winning_seeds"]), 36)
        self.assertIn("3648", r["audit"][-1])

    def test_published_labels_match_replicated_controls(self):
        # Exercise every lookup against the published pair counts. The separate
        # integration test above exercises the slow native study audit once.
        from examples.research.duet.experience.duplication import panel_audit
        rows = panel_audit.read(study.DUP/"paired.csv")
        with patch.object(panel_audit, "run"):
            for row in rows:
                name = row["study"] + "/" + row["comparison"]
                with self.subTest(name=name):
                    out = study.published(name, False)
                    if not name.endswith("_response"):
                        self.assertEqual(out["wins"]-out["losses"], out["left_survived"]-out["right_survived"])
        self.assertEqual(len(rows), 32)

    def test_rare_tail_not_rounded_to_zero(self):
        from decimal import Decimal
        a = dict.fromkeys(range(2048), True)
        b = dict.fromkeys(a, False)
        result = study.contrast(a, b, 2, False)
        self.assertTrue(Decimal(0) < Decimal(result["adjusted"]) < Decimal("1e-500"))

    def test_public_registry_and_byte_identity(self):
        plan = self.plan()
        self.assertEqual(plan["assignments"], 9)
        self.assertEqual(plan["manifest_sha256"], self.plan("--verify")["manifest_sha256"])
        with self.assertRaisesRegex(ValueError, "already reserved"):
            self.plan()
        with self.assertRaisesRegex(ValueError, "reserved by pilot"):
            self.plan(name="confirm", first=1300000000, field_first=self.design["first"])
        with self.assertRaisesRegex(ValueError, "reserved by pilot"):
            self.plan(name="gpu", backend="cuda", arms=[["copy",1,0,0],["sham",0,0,0]],contrasts=[["copy","sham"]])
        (self.registry/"pilot/assignments.csv").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            self.plan("--verify")

    def test_reserved_identifiers(self):
        for first in (1900000000,1950000001,2251000001,1647100013,2480000309,2538000000):
            with self.subTest(first=first), self.assertRaisesRegex(ValueError, "scheduled identifier"):
                self.plan(first=first)
        self.results.write_text("1200000001\n")
        with self.assertRaisesRegex(ValueError, "external reservation"):
            self.plan("--reserved",self.results)
        self.assertFalse((self.registry/"pilot").exists())

    def test_bad_spec(self):
        for changes in (dict(first=True), dict(stride=0), dict(founders=0), dict(name="../overwrite"),
                        dict(name=".lock"), dict(first=2**32-1), dict(extra=1), dict(prefix=57601),
                        dict(arms=["a","a"]), dict(field_first=self.design["first"]+1009),
                        dict(contrasts=[["copy","copy"]]), dict(contrasts=[["copy","sham"],["sham","copy"]])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.plan(**changes)

    @patch.object(study.subprocess, "run")
    def test_survey_export_and_failed_audit(self, audit):
        folder = self.root / "survey"
        folder.mkdir()
        (folder/"plan.json").write_text(json.dumps(dict(first=0, n=3, arms=[0,8])))
        table = folder / "origins.csv"
        sample = "seed,living,end,restricted\n2251000001,0,,\n2251015014,11,0,9\n2251030027,5,4,0\n"
        table.write_text(sample)
        audit.return_value.returncode = 1
        audit.return_value.stderr = "bad evidence"
        argv = ("analyze", "--survey", folder, "--write-pairs", self.results)
        with self.assertRaisesRegex(ValueError, "audit failed"):
            self.command(*argv)
        self.assertFalse(self.results.exists())
        audit.return_value.returncode = 0
        r = self.command(*argv)
        self.assertIn("--audit", audit.call_args.args[0])
        self.assertEqual((r["assigned"], r["early_losses"], r["wins"], r["losses"]), (3,1,1,1))
        self.assertNotIn("p", r)
        self.assertEqual(len(self.results.read_text().splitlines()), 7)
        with self.assertRaises(FileExistsError):
            self.command(*argv)
        table.write_text(sample.replace("11,0,9", "11,0,"))
        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            self.command("analyze", "--survey", folder)

    @patch.object(study, "check_public")
    def test_all_starts_and_multiplicity(self, _):
        self.plan()
        rows = (self.registry/"pilot/assignments.csv").read_text().splitlines()
        values = [r + (",0,0" if ",sham," in r else ",1,1") for r in rows[1:]]
        prefix = rows[0]+",entry_active,active\n"
        self.results.write_text(prefix+"\n".join(reversed(values)))
        r = self.analyze()
        self.assertEqual(r["early_losses"]["sham"],3)
        self.assertEqual(r["contrasts"][0]["assigned"],3)
        self.assertEqual(r["contrasts"][0]["p"],"0.25")
        self.assertEqual(r["contrasts"][0]["adjusted"],"0.50")
        for changed in (values[:-3],values+[values[0]],values[:-1]+[values[0]],
                        [values[0][:-3]+"0,1"]+values[1:]):
            self.results.write_text(prefix+"\n".join(changed))
            with self.assertRaises(ValueError):
                self.analyze()

    @patch.object(study, "check_public")
    def test_gpu_assignment_and_mismatch(self, _):
        from examples.research.duet.experience.cuda import backend
        self.plan(backend="cuda", arms=[["copy",1,0,0], ["sham",1,0,4]], contrasts=[["copy","sham"]],
                  field_first=1200001001)
        plan = backend.read_plan(self.registry/"pilot/plan.txt")
        self.assertEqual(plan[0], "1200000001 1 0 0 1200001001 57600 14400")
        records = []
        for line in plan:
            r = dict.fromkeys(backend.COLUMNS, 0)
            r.update(zip(backend.INPUT, line.split()))
            r.update(dev_ticks=1, dev_decisions=256, entry_hash=7,final_hash=7)
            records.append(r)

        def emit():
            self.results.write_bytes(backend.HEADER+b"".join((",".join(map(str,row.values()))+"\n").encode()
                                                              for row in records))
        emit()
        self.assertEqual(self.analyze()["contrasts"][0]["ties"],3)
        records[-1]["entry_hash"] = 8
        emit()
        with self.assertRaisesRegex(ValueError, "inconsistent fork"):
            self.analyze()
        records[0]["field"] = 99
        emit()
        with self.assertRaisesRegex(ValueError, "wrong input"):
            self.analyze()


if __name__ == "__main__":
    unittest.main()
