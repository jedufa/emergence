"""Lifetime operator round trips. No compiler, campaign or network required."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.assist import main
from examples.research.duet.autopilot.lifetime.threshold import archive


class Lifetime(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)/"case"

    def command(self, *args, status=0):
        out, err = StringIO(), StringIO()
        with patch("subprocess.Popen", side_effect=AssertionError("offline only")), \
                redirect_stdout(out), redirect_stderr(err):
            code = main(["investigate", "lifetime", *map(str, args)])
        self.assertEqual(code, status, err.getvalue() or out.getvalue()[:300])
        return json.loads(err.getvalue() if code == 2 else out.getvalue())

    def test_investigate_history_and_recount(self):
        brief = self.command("--history", "--stock", "8", "--out", self.root)
        arm = brief["switch"]
        self.assertEqual([arm[k] for k in ("copies", "complete", "complete_without_harvest")],
                         [256, 146, 92])
        self.assertEqual(brief["cohort"]["entrants"], 126)
        self.assertEqual(brief["complete_without_harvest_verdict"], "INSUFFICIENT_EXPOSURE")
        self.assertEqual(self.command("--audit", self.root), brief)
        with patch.object(archive, "_PIN", "0"*64):
            self.assertEqual(self.command("--audit", self.root, status=1)["verdict"], "INVALID")

    def test_controls_repeatably_audited(self):
        brief = self.command("--controls", "--out", self.root)
        self.assertEqual(brief["constructed"]["verdict"], "SUPPORTED_EFFECT")
        self.assertEqual(brief["fixed"]["verdict"], "BELOW_TARGET")
        self.assertEqual(brief["learning"], "UNASSESSED")
        self.assertFalse(brief["scheduled"] or brief["execution_authority"])
        for _ in range(2):
            self.assertEqual(self.command("--audit", self.root, "--expect", brief["receipt_sha256"]), brief)
        self.assertFalse(self.command("--audit", self.root, "--expect", "0"*64, status=1)["ok"])

    def test_no_loss_replacement(self):
        with patch("os.nice", return_value=19):
            result = self.command("--demo", "--case", 1781100233, "--jobs", 1, "--out", self.root)
        self.assertEqual((result["assigned"], result["sampled"], result["entrants"]), (1, 0, 0))
        self.assertIsNone(result["uid"])
        self.assertEqual(result["verdict"], "INSUFFICIENT_EXPOSURE")
        self.assertEqual(self.command("--audit", self.root), result)

    def test_damaged_and_incomplete_cases_are_invalid(self):
        self.command("--controls", "--out", self.root)
        for name in ("review/book.json", "review/Review.md", "review/Investigator.html",
                     "verdict.json", "evidence.json", "receipt.json"):
            with self.subTest(name=name):
                path = self.root/name
                original = path.read_bytes()
                path.write_bytes(original+b" ")
                self.assertEqual(self.command("--audit", self.root, status=1)["verdict"], "INVALID")
                path.unlink()
                self.assertEqual(self.command("--audit", self.root, status=1)["validity"], "INVALID")
                path.write_bytes(original)
        (self.root/"receipt.json").write_text('{"files":{},"files":{}}')
        self.assertIn("duplicate", self.command("--audit", self.root, status=1)["reason"])

    def test_refuse_overwrite_mixed_modes_and_multiple_workers(self):
        self.command("--controls", "--out", self.root)
        for argv in (("--demo", "--out", self.root), ("--demo", "--jobs", "2"),
                     ("--audit", self.root, "--out", self.root), ("--demo", "--history"),
                     ("--controls", "--case", 42), ("--demo", "--stock", "8")):
            with self.subTest(argv=argv), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                try:
                    code = main(["investigate", "lifetime", *map(str, argv)])
                except SystemExit as exc:
                    code = exc.code
                self.assertEqual(code, 2)
        self.assertTrue(self.command("--audit", self.root)["ok"])
