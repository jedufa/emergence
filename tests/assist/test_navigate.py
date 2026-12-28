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
        opt = self.parser.parse_args(list(map(str, args)))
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

    def test_roadmap_change_is_visible_in_incremental_handoff(self):
        path = self.root.parent/"start.json"
        self.put("ROADMAP.md", "# Plan\n\n## Start here\n\nStudy adaptation.\n")
        self.manifest()
        self.call("resume", "--save",path)
        still = self.call("resume","--restore",path,"--delta")
        self.assertIn("ROADMAP.md#start-here",still["scope"])
        self.assertNotIn("direction",still)
        self.put("ROADMAP.md", "# Plan\n\n## Start here\n\nStudy memory.\n")
        revised = self.call("resume","--restore",path,"--delta")
        self.assertFalse(revised["handoff_changed"])
        self.assertEqual(revised["direction"]["goal"],"Study memory.")
        (self.root/nav.ROADMAP).unlink()
        missing = self.call("resume","--restore",path,"--delta")
        self.assertIsNone(missing["direction"])
        self.assertTrue(missing["changed"])

    def test_prior_handoff_cannot_override_new_priority(self):
        (self.root/nav.HANDOFF).write_text(
            "# Task\n## Current CPU result\n" + "Evidence. "*100 +
            "\n**Next CPU priority.** Keep both controls.\n## Previous live handoff · date\nStale plan.\n")
        report = self.call("resume")
        self.assertEqual(report["sections"][-1]["excerpt"], "Keep both controls.")
        self.assertNotIn("Stale plan", str(report))
        self.assertEqual(self.call("evidence", "stale plan")["matches"], 0)

    def test_resume_after_commit(self):
        self.git("init")
        self.git("add", ".")
        self.git("commit", "-m", "base")
        path = self.root.parent/"session.json"
        report = self.call("resume", "--save", str(path), "--topic", "signed harvest")
        self.assertEqual(len(report["head"]), 40)
        (self.root/nav.HANDOFF).write_text("# Changed\n\nCheck field.\n")
        self.git("commit", "-am", "revision")
        updated = self.call("resume", "--restore", str(path))
        self.assertTrue(updated["handoff_changed"])
        self.assertEqual(updated["related"]["matches"], 2)
        self.assertEqual(updated["delta"]["changed"], [nav.HANDOFF])
        with self.assertRaises(ValueError):
            self.call("resume", "--since", "does-not-exist")

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.root), "-c", "user.name=Test",
             "-c", "user.email=test@example.invalid", *args], stderr=subprocess.PIPE)

    def test_repeated_delta_and_local_edits(self):
        path = self.root.parent/"revision.json"
        handoff = self.root/nav.HANDOFF
        handoff.write_text("# Guide\n**Next CPU priority.** Fresh keys.\n"
                           "**Next GPU priority.** Resolve collisions.\n")
        self.git("init")
        self.git("add", ".")
        self.git("commit", "-m", "from source")
        self.call("resume", "--save", path, "--note", "Check admission")
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        result = self.call("resume", "--restore", path, "--delta")
        self.assertFalse(result["changed"])
        self.assertEqual(result["cpu"], nav.HANDOFF+":2")
        self.assertEqual(result["gpu"], nav.HANDOFF+":3")
        self.assertEqual(result["note"], "Check admission")
        self.assertEqual(result["worktree"], "clean")
        self.assertNotIn("sections", result)
        self.assertNotIn("head", result)
        full = self.call("--full","resume","--restore",path,"--delta")
        self.assertEqual(full["head"], json.loads(path.read_bytes())["checkpoint"]["head"])
        self.assertLess(len(json.dumps(result)), 230)

        # Add an untracked private file. The report can indicate the dirty
        # checkout without leaking the contents or name.
        (self.root/"private-output").write_text("never copy")
        self.git("mv", "gpu/kernel.cu", "gpu/renamed.cu")
        handoff.write_text("# Guide\n**Next CPU priority.** Failed to replicate.\n")
        (self.root/"proof/population.csv").unlink()
        changed = self.call("resume", "--restore", path, "--delta")
        self.assertTrue(changed["changed"])
        self.assertEqual(changed["worktree"], "dirty")
        self.assertEqual(changed["added"], ["gpu/renamed.cu"])
        self.assertEqual(changed["removed"], ["gpu/kernel.cu", "proof/population.csv"])
        self.assertEqual(changed["modified"], [nav.HANDOFF])
        self.assertEqual(changed["sections"][0]["excerpt"], "Failed to replicate.")
        self.assertEqual(changed["removed_sections"], ["Next GPU priority."])
        self.assertIsNone(changed["gpu"])
        self.assertNotIn("private-output", str(changed))
        self.assertNotIn("never copy", str(changed))

        # Another same-size change in a file which is already dirty.
        second = self.root.parent/"next.json"
        self.call("resume", "--save", second)
        handoff.write_text(handoff.read_text().replace("Failed", "Unable"))
        self.assertEqual(self.call("resume", "--restore", second, "--delta")["modified"],
                         [nav.HANDOFF])

    def test_checkpoint_bound_to_archive_or_git_history(self):
        path = self.root.parent/"archive.json"
        self.call("resume", "--save", path)
        self.assertFalse(self.call("resume", "--restore", path, "--delta")["changed"])
        alias = self.root.parent/"alias"
        alias.symlink_to(path)
        with self.assertRaises(ValueError):
            self.call("resume", "--restore", alias, "--delta")
        elsewhere = self.root.rename(self.root.parent/"other")
        with patch.object(nav, "ROOT", elsewhere), self.assertRaises(ValueError):
            self.call("resume", "--restore", path, "--delta")
        elsewhere.rename(self.root)
        self.git("init")
        self.git("add", ".")
        self.git("commit", "-m", "original")
        with self.assertRaises(ValueError):
            self.call("resume", "--restore", path)
        saved = self.root.parent/"first.json"
        self.call("resume", "--save", saved)
        self.git("checkout", "--orphan", "other")
        self.git("commit", "-m", "other root with identical files")
        with self.assertRaisesRegex(ValueError, "unrelated"):
            self.call("resume", "--restore", saved, "--delta")
        with self.assertRaises(ValueError):
            self.call("resume", "--delta")

    def test_wrong_inventory_or_git_target(self):
        path = self.root.parent/"saved.json"
        self.call("resume", "--save", path)
        saved = json.loads(path.read_bytes())
        saved["checkpoint"]["files"] = []
        saved["digest"] = nav.digest(json.dumps(saved["checkpoint"], sort_keys=True).encode())
        path.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "snapshot inventory"):
            self.call("resume", "--restore", path, "--delta")
        self.git("init")
        with patch.dict(nav.os.environ, {"GIT_INDEX_FILE": str(path)}), self.assertRaisesRegex(
                ValueError, "Git target overrides"):
            self.call("resume")

    def test_rolling_checkpoint_keeps_track_priorities_visible(self):
        old = self.root.parent/"before.json"
        new = self.root.parent/"after.json"
        self.call("resume", "--save", old)
        original = old.read_bytes()
        (self.root/nav.HANDOFF).write_text(
            "".join(f"## Section {n}\nNew result.\n" for n in range(13))
            + "**Next CPU priority.** Fresh.\n**Next GPU priority.** Hold.\n")
        r = self.call("resume", "--restore", old, "--delta", "--save", new)
        self.assertEqual(len(r["sections"]), 10)
        self.assertEqual(r["section_count"], 15)
        self.assertEqual([x["excerpt"] for x in r["sections"][-2:]], ["Fresh.", "Hold."])
        self.assertEqual(self.call("resume")["sections"][-2:], r["sections"][-2:])
        self.assertEqual(old.read_bytes(), original)
        self.assertFalse(self.call("resume", "--restore", new, "--delta")["changed"])
        with self.assertRaises(FileExistsError):
            self.call("resume", "--restore", new, "--delta", "--save", old)

    def test_checkpoint_detects_committed_deletions_and_limits(self):
        self.git("init")
        self.git("add", ".")
        self.git("commit", "-m", "first")
        path = self.root.parent/"base.json"
        self.call("resume", "--save", path)
        self.git("rm", "gpu/terrain.cuh")
        for i in range(13):
            self.put(f"new/{i}.md", "new")
        self.git("add", "new")
        self.git("commit", "-m", "second")
        r = self.call("resume", "--restore", path, "--delta")
        self.assertEqual(r["worktree"], "clean")
        self.assertEqual((r["added_count"], len(r["added"])), (13, 10))
        self.assertEqual(r["removed"], ["gpu/terrain.cuh"])
        self.assertNotEqual(r["since"], r["head"])
        expanded = self.call("--full", "resume", "--restore", path, "--delta")
        self.assertEqual(len(expanded["added"]), 13)

    def test_static_python_alias_dotted_and_decoy_imports(self):
        self.put("engine/__init__.py", "")
        self.put("engine/sub/worker.py", "from .. import (\n # fallback\n move as mover,\n)\n")
        self.put("engine/probe.py", "# from engine import move\n"
                 "doc = '''\nfrom engine import move\n'''\n")
        self.put("tests/test_worker.py", "import os; import engine.sub.worker as w\n")
        self.manifest()
        path = "engine/physics.py"
        brief = self.call("code", "impact", path, "--brief", "--limit", 1)
        self.assertEqual((brief["direct"], brief["indirect"]), (1, 1))
        self.assertEqual((len(brief["tests"]), brief["test_count"]), (1, 2))
        chain = self.call("code", "impact", path, "--why", "tests/test_worker.py")
        self.assertEqual(chain["chain"], [path, "engine/move.py", "engine/sub/worker.py",
                                          "tests/test_worker.py"])
        self.assertIn(chain["chain"], self.call("--full", "code", "impact", path)["test_paths"])
        self.assertFalse(self.call("code", "impact", path, "--why", "engine/probe.py")["chain"])
        self.assertIn("tests/test_worker.py",
                      self.call("code", "impact", "engine/__init__.py", "--brief")["tests"])

    def test_native_transitive_cycles_continuation_and_comments(self):
        self.put("gpu/child.cuh", '#include \\\n "kernel.cu"\n#include "cycle.hpp"\n')
        self.put("gpu/cycle.hpp", '#include "child.cuh"\n')
        self.put("tests/smoke.cxx", '#include <gpu/cycle.hpp>\n')
        self.put("tests/decoy.cxx", '/*\n#include <gpu/cycle.hpp>\n*/\n'
                 'auto fragment=R"src(\n#include <gpu/child.cuh>\n)src";\n')
        self.manifest()
        path = "gpu/terrain.cuh"
        brief = self.call("code", "impact", path, "--brief")
        self.assertEqual((brief["direct"], brief["indirect"]), (1, 2))
        self.assertEqual(brief["tests"], ["gpu/runner_test.cpp", "tests/smoke.cxx"])
        self.assertEqual(self.call("code", "impact", path, "--why", "tests/smoke.cxx")["chain"],
                         [path, "gpu/kernel.cu", "gpu/child.cuh", "gpu/cycle.hpp", "tests/smoke.cxx"])
        with self.assertRaises(ValueError):
            self.call("code", "impact", "typo.cu", "--brief")
        with self.assertRaises(ValueError):
            self.call("code", "impact", path, "--why", "typo.cu")
        (self.root/path).unlink()
        with self.assertRaises(ValueError):
            self.call("code", "impact", path, "--brief")
