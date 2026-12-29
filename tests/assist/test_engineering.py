"""Git operations use disposable local repositories. CI responses are simulated."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.assist import engineering as eng
from tools.assist import main


class Engineering(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"sample"
        self.root.mkdir()
        self.origin = self.root.parent/"origin.git"
        self.git("init", "--quiet", "--initial-branch=main")
        self.git("config", "user.name", "local-test")
        self.git("config", "user.email", "test@users.noreply.github.com")
        self.git("init", "--quiet", "--bare", str(self.origin))
        self.git("remote", "add", "origin", str(self.origin))
        for p in eng.MANIFESTS:
            (self.root/p).write_text("initial")
        release = self.root/"tools/release"
        release.mkdir(parents=True)
        shutil.copyfile(eng.ROOT/"tools/release/update_manifest.py", release/"update_manifest.py")
        self.first = self.commit("first")

    def git(self, *args):
        return eng.git(*args, root=self.root)

    def commit(self, text):
        (self.root/"study.txt").write_text(text+"\n")
        self.git("add", ".")
        self.git("commit", "-qm", text)
        return self.git("rev-parse", "HEAD")

    def test_manifest_conflict_never_duplicates_index_stages(self):
        manifest = self.root/"SOURCE_MANIFEST.json"
        self.git("switch","-qc","other")
        manifest.write_text("other\n")
        self.git("commit","-qam","other manifest")
        self.git("switch","-q","main")
        manifest.write_text("main\n")
        self.git("commit","-qam","main manifest")
        merge = subprocess.run(["git","merge","other"],cwd=self.root,capture_output=True)
        self.assertNotEqual(merge.returncode,0)
        self.assertIn("SOURCE_MANIFEST.json",self.git("ls-files","-u"))
        def read():
            return [(self.root/p).read_bytes() for p in eng.MANIFESTS]
        def generate():
            return subprocess.run([*eng.PYTHON,"tools/release/update_manifest.py"],
                                  cwd=self.root,capture_output=True)
        original = read()
        blocked = generate()
        self.assertNotEqual(blocked.returncode,0)
        self.assertIn(b"merge conflicts",blocked.stderr)
        self.assertEqual(read(),original)
        self.git("checkout","--ours","--","SOURCE_MANIFEST.json")
        self.git("add","SOURCE_MANIFEST.json")
        self.assertEqual(generate().returncode,0)
        self.assertEqual((self.root/"MANIFEST.in").read_text().splitlines().count(
            "include SOURCE_MANIFEST.json"),1)
        once = read()
        self.assertEqual(generate().returncode,0)
        self.assertEqual(read(),once)

    def test_line_oriented_manifest_preserves_every_entry(self):
        import hashlib
        paths = ['sample-'+str(i)+'.txt' for i in range(32)]
        for name in paths:
            (self.root/name).write_text(name)
        self.git("add", *paths)
        subprocess.run([*eng.PYTHON, "tools/release/update_manifest.py"], cwd=self.root, check=True,
                       capture_output=True)
        raw = (self.root/"SOURCE_MANIFEST.json").read_text()
        info = json.loads(raw)
        self.assertEqual(info["schema_version"], "emergence_public_source_manifest_v1")
        self.assertLess(len(raw), len(json.dumps(info, indent=2)))
        self.assertEqual([x["path"] for x in info["files"]],
                         [p for p in self.git("ls-files").splitlines() if p != "SOURCE_MANIFEST.json"])
        for row in info["files"]:
            content = (self.root/row["path"]).read_bytes()
            self.assertEqual((row["bytes"],row["sha256"]), (len(content),hashlib.sha256(content).hexdigest()))
            self.assertTrue(row["attribution"])

    def test_prepare_scoped_to_reviewed_files(self):
        (self.root/"reviewed").write_text("ready")
        self.git("add", "reviewed")
        (self.root/"untracked").write_text("keep out")
        with patch.object(eng, "ROOT", self.root):
            # git() defaults to the checkout at import time.
            original = eng.git
            with patch.object(eng, "git", side_effect=lambda *a: original(*a, root=self.root)):
                result = eng.prepare()
                self.assertEqual(result["untracked_count"], 1)
                self.assertEqual(set(result["staged"]), {"reviewed", *eng.MANIFESTS})
                self.assertNotIn("untracked", (self.root/"MANIFEST.in").read_text())
                (self.root/"study.txt").write_text("unstaged")
                with self.assertRaisesRegex(ValueError, "unstaged"):
                    eng.prepare()

    def test_create_fast_forward_wrong_base_and_rollback(self):
        ref = eng.branch_ref("research/check", self.root)
        def publish(base, commit):
            return eng.push_verified(self.root, ref, base, commit)
        self.assertTrue(publish("new", self.first)["ok"])
        self.assertEqual(eng.remote_head(ref, self.root), self.first)
        second = self.commit("second")
        with self.assertRaisesRegex(ValueError, "remote moved"):
            publish("new", second)
        self.assertTrue(publish(self.first, second)["ok"])
        self.git("checkout", "--detach", self.first)
        with self.assertRaisesRegex(ValueError, "merge-base"):
            publish(second, self.first)
        self.assertEqual(eng.remote_head(ref, self.root), second)

    def test_destination_and_untrusted_ref(self):
        for bad in ("--all", "../../main", "HEAD:main", "invalid@{"):
            with self.assertRaises(ValueError):
                eng.branch_ref(bad, self.root)
        self.git("remote", "set-url", "--push", "origin", str(self.root.parent/"other"))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            eng.push_verified(self.root, "refs/heads/example", "new", self.first)

    def test_ci_requires_right_sha_workflow_and_repository(self):
        record = dict(name="public source validation", head_sha=self.first, head_branch="main", event="push",
                      repository=dict(full_name="sample/project"),
                      status="completed", conclusion="success", html_url="fixture")
        with patch.object(eng, "github_repo", return_value="sample/project"), patch.object(eng.subprocess, "run") as call:
            for delta in ({}, {"name":"unrelated"}, {"head_sha":"other"}, {"head_branch":"other"}, {"event":"pull_request"},
                          {"status":"queued"}, {"conclusion":"failure"},
                          {"repository":{"full_name":"another/project"}}):
                response = dict(total_count=1, workflow_runs=[dict(record, **delta)])
                call.return_value = subprocess.CompletedProcess([], 0, json.dumps(response).encode())
                self.assertEqual(eng.checks_for(self.first, 0, "main")["ok"], not delta)

    def test_d4_discovery_includes_native_and_evidence_checks(self):
        for name in ("ecology.hpp", "data/pilot/results.csv"):
            suites, unknown = eng.select([eng.DUET+"d4/"+name])
            self.assertEqual((suites, unknown), (["assist", "autopilot", "cpu", "d4", "lifetime"], []))
        for suite in ("test_evidence", "test_paired", "test_functional", "test_replication",
                      "test_portability", "test_pressure", "test_temporal", "test_admission",
                      "test_archive",
                      "expansion.test_alternating",
                      "test_alternation",
                      "test_isolated_loop",
                      "test_held_loop",
                      "test_pressure_archive",
                      "test_transfer288",
                      "test_exceptional",
                      "test_control_fields",
                      "test_origins",
                      "test_segregation",
                      "test_reachable",
                      "test_latent",
                      "test_realized"):
            self.assertIn("examples.research.duet.d4."+suite, eng.SUITES["d4"][1])

    def test_lifetime_discovery(self):
        path = eng.DUET+"autopilot/lifetime/"
        suites, unknown = eng.select([path+"ecology/probe.cpp"])
        self.assertEqual((suites, unknown), (["assist", "autopilot", "consult", "lifetime"], []))
        # unittest silently skips a subdirectory without a package marker.
        # Check the public inventory, including trees distributed without .git.
        entries = (eng.ROOT/"MANIFEST.in").read_text().splitlines()
        tests = [line.split(" ", 1)[1] for line in entries if line.startswith("include "+path)
                 and Path(line).name.startswith("test_") and line.endswith(".py")]
        self.assertGreaterEqual(len(tests), 11)
        for name in tests:
            directory = (eng.ROOT/name).parent
            while directory != eng.ROOT/path:
                self.assertTrue((directory/"__init__.py").is_file(), name)
                directory = directory.parent

    def test_selection_and_zero_test_detection(self):
        suites, unknown = eng.select([eng.CUDA+"overnight/run.py", "tools/assist/a.py", "unknown"])
        self.assertIn("overnight", suites)
        self.assertIn("assist", suites)
        self.assertEqual(unknown, ["unknown"])
        with patch.object(eng.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"Ran 0 tests in 0s")):
            self.assertFalse(eng.run_suite("assist")["ok"])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["regress", "--plan", "--path", "unknown"]), 0)
        self.assertIn("cpu", json.loads(out.getvalue())["suites"])
