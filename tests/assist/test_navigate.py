"""Portable views work on a source archive and after a fresh Git checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.assist import navigate as nav


class PortableViews(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "repo"
        self.root.mkdir()
        patcher = patch.object(nav, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument("--full", action="store_true")
        nav.register(self.parser.add_subparsers())
        self.rows = []
        self.put(nav.HANDOFF, "# Task\n\n## Live handoff\n\nInspect the result.\n\n"
                 "### Next step\n\nCheck sham control.\n\n## Historical instruction\n\n"
                 "Obsolete procedure.\n")
        self.put("proof/RESULTS.md", "# Main\n\nSigned harvest 57 of 256.\n\n"
                 "Limitations include unpriced sensing.\n")
        self.put("proof/population.csv", "arm,founders,alive\nsigned_harvest,256,57\n")
        self.put("engine/physics.py", "def energy_cost(n):\n    return n + 4\n")
        self.put("engine/move.py", "from .physics import energy_cost\n")
        self.put("tests/test_move.py", "import engine.move as runner\n")
        self.put("gpu/terrain.cuh", "inline int terrain(int n) { return n; }\n")
        self.put("gpu/kernel.cu", '#include "terrain.cuh"\n')
        self.put("gpu/runner_test.cpp", '#include "kernel.cu"\n')
        self.manifest()

    def put(self, path, text):
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        self.rows.append(dict(path=path, sha256=hashlib.sha256(text.encode()).hexdigest()))

    def manifest(self):
        (self.root/"SOURCE_MANIFEST.json").write_text(json.dumps(dict(files=self.rows)))

    def call(self, *args):
        opt = self.parser.parse_args(args)
        return opt.handler(opt)

    def test_scoped_evidence(self):
        found = self.call("evidence", "signed harvest")
        self.assertEqual(found["matches"], 2)
        self.assertIn("unpriced", found["possible_limits"][0]["excerpt"])
        self.assertEqual(found["evidence"][0]["manifest"], "matches")
        path = self.root / "proof/RESULTS.md"
        path.write_text(path.read_text().replace("57", "58"))
        row = self.call("evidence", "--read", "proof/RESULTS.md:3", "--limit", "1")
        self.assertEqual(row["manifest"], "changed")
        self.assertEqual(row["lines"], ["Signed harvest 58 of 256."])
        self.assertEqual(self.call("evidence", "obsolete procedure")["matches"], 0)

    def test_symlink_missing_and_untracked(self):
        (self.root/"proof/population.csv").unlink()
        external = self.root.parent/"private.md"
        external.write_text("Secret test string")
        path = self.root / "proof/RESULTS.md"
        path.unlink()
        path.symlink_to(external)
        (self.root/"untracked.md").write_text("Secret test string")
        result = self.call("evidence", "secret")
        self.assertEqual(result["matches"], 0)
        self.assertEqual(result["unavailable_count"], 2)
        for loc in ("untracked.md:1", "proof/RESULTS.md:1", "../private.md:1"):
            with self.assertRaises(ValueError):
                self.call("evidence", "--read", loc)

    def test_navigation(self):
        r = self.call("code", "explain", "energy_cost")
        self.assertEqual(r["locations"][0]["at"], "engine/physics.py:1")
        self.assertIn("return n", r["locations"][0]["excerpt"])
        self.assertEqual(r["consumers"], ["engine/move.py"])
        self.assertEqual(r["tests"], ["tests/test_move.py"])
        r = self.call("code", "impact", "gpu/terrain.cuh")
        self.assertEqual(r["locations"][0]["symbol"], "terrain")
        self.assertEqual(r["consumers"], ["gpu/kernel.cu"])
        self.assertEqual(r["tests"], ["gpu/runner_test.cpp"])
        self.assertEqual(self.call("code", "impact", "fictitious")["matches"], 0)

    def test_cross_language_mechanism_and_exact_table_pointer(self):
        self.put("duet/a.py", "def mutation():\n    return 3\n")
        self.put("duet/b.hpp", "int mutate(int r) { return r + 1; }\n")
        self.put("duet/c.cuh", "__device__ int mutate(int r) { return r + 1; }\n")
        self.put("duet/d.hpp", "int permutations() { return 1; }\n")
        self.put("duet/DISCOVERY.md", "| Arm | n |\n| --- | --- |\n"
                 "| Unsigned costs | 1 |\n| Signed costs | 4 |\n")
        self.manifest()
        hits = self.call("code", "explain", "duet mutation")["locations"]
        self.assertEqual(len(hits), 3)
        self.assertEqual({h["language"] for h in hits}, {"python", "native", "cuda"})
        result = self.call("evidence", "signed costs")["evidence"][0]
        self.assertEqual(result["at"], "duet/DISCOVERY.md:4")
        self.assertEqual(self.call("evidence", "--read", result["at"])["lines"],
                         ["| Signed costs | 4 |"])

    def test_archive_resume_and_integrity(self):
        path = self.root.parent/"session.json"
        report = self.call("resume", "--save", str(path), "--note", "Check exposure")
        self.assertIsNone(report["head"])
        self.assertNotIn("Obsolete", str(report))
        self.assertEqual(self.call("resume", "--restore", str(path))["note"], "Check exposure")
        with self.assertRaises(FileExistsError):
            self.call("resume", "--save", str(path))
        data = json.loads(path.read_text())
        data["checkpoint"]["note"] = "modified"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
            self.call("resume", "--restore", str(path))

    def test_roadmap_survives_handoff_replacement(self):
        self.assertNotIn("direction", self.call("resume"))
        self.put("ROADMAP.md", "# Plan\n\n## Start here\n\nStudy adaptation.\n\nOther work.\n")
        self.assertNotIn("direction", self.call("resume"))  # Not indexed yet.
        self.manifest()
        pointer = "ROADMAP.md#start-here"
        report = self.call("resume")
        self.assertEqual(report["direction"], dict(source=pointer, goal="Study adaptation.", manifest="matches"))
        self.assertNotIn("Other work", str(report))
        (self.root/nav.HANDOFF).write_text(
            "# Task\n\n[Plan](ROADMAP.md#start-here)\n\n**Next GPU priority.** Retest.\n")
        updated = self.call("resume")
        self.assertEqual(updated["direction"], report["direction"])
        self.assertEqual(updated["pointers"], [pointer])
        self.assertEqual(updated["sections"][-1]["excerpt"], "Retest.")
        (self.root/nav.ROADMAP).unlink()
        self.assertNotIn("direction", self.call("resume"))

    def test_prior_handoff_cannot_override_new_priority(self):
        (self.root/nav.HANDOFF).write_text(
            "# Task\n## Current CPU result\n" + "Evidence. "*100 +
            "\n**Next CPU priority.** Keep both controls.\n## Previous live handoff · date\nStale plan.\n")
        report = self.call("resume")
        self.assertEqual(report["sections"][-1]["excerpt"], "Keep both controls.")
        self.assertNotIn("Stale plan", str(report))
        self.assertEqual(self.call("evidence", "stale plan")["matches"], 0)

    def test_resume_after_commit(self):
        def git(*args):
            subprocess.run(["git", "-C", str(self.root), "-c", "user.name=Test",
                            "-c", "user.email=test@example.invalid", *args],
                           capture_output=True, check=True)
        git("init")
        git("add", ".")
        git("commit", "-m", "base")
        path = self.root.parent/"session.json"
        report = self.call("resume", "--save", str(path), "--topic", "signed harvest")
        self.assertEqual(len(report["head"]), 40)
        (self.root/nav.HANDOFF).write_text("# Changed\n\nCheck field.\n")
        git("commit", "-am", "revision")
        updated = self.call("resume", "--restore", str(path))
        self.assertTrue(updated["handoff_changed"])
        self.assertEqual(updated["related"]["matches"], 2)
        self.assertEqual(updated["delta"]["changed"], [nav.HANDOFF])
        with self.assertRaises(ValueError):
            self.call("resume", "--since", "does-not-exist")
