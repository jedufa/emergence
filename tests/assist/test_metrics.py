"""Accounting is local and independent of the action being measured."""
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.assist import main


class Metrics(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.log = self.root/"usage.jsonl"
        env = patch.dict(os.environ, EIEL_ASSIST_METRICS=str(self.log))
        env.start()
        self.addCleanup(env.stop)

    def invoke(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(main(list(map(str, args))), status, err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_exact_bytes_and_no_content(self):
        # A spatially private input path, one Unicode measurement and an error.
        a, b = self.root/"before.csv", self.root/"after.csv"
        a.write_text("seed,tick,agent,observation\n5,1,7,é\n")
        b.write_text(a.read_text().replace("é", "ø"))
        out1, _ = self.invoke("diagnose", a, a)
        out2, _ = self.invoke("diagnose", a, b, status=1)
        _, err = self.invoke("diagnose", a, b.with_name("missing.csv"), status=2)
        out3, _ = self.invoke("tracks")
        report = json.loads(self.invoke("metrics")[0])
        self.assertEqual(report["total"]["calls"], 4)
        self.assertEqual(report["total"]["bytes"], len((out1+out2+err+out3).encode()))
        self.assertEqual([report["total"][key] for key in ("observed","pass","fail","error")], [1]*4)
        self.assertIsNone(report["session"])
        self.assertNotIn("é", self.log.read_text())
        self.assertNotIn(str(a), self.log.read_text())
        self.assertEqual(self.log.stat().st_mode & 0o777, 0o600)
        # Metrics calls do not log themselves or silently extrapolate token counts.
        session = self.root/"mock.jsonl"
        session.write_text(json.dumps({"type":"event_msg","payload":{"type":"token_count",
            "info":{"total_token_usage":{"input_tokens":12,"cached_input_tokens":3}}}})+"\n")
        result = json.loads(self.invoke("metrics","--session",session)[0])
        self.assertEqual(result["session"]["uncached_input_tokens"],9)
        self.assertIsNone(result["session"]["output_tokens"])
        self.assertEqual(report["total"],result["total"])

    def test_unsafe_targets_never_clobbered(self):
        self.log.write_text("private log\n")
        self.log.chmod(0o600)
        alias = self.root/"alias"
        alias.symlink_to(self.log)
        for path in (self.log, alias, Path("relative")):
            out, err = self.invoke("--metrics-path", path, "tracks")
            self.assertIn("tracks", json.loads(out))
            self.assertIn("could not be recorded", err)
        self.assertEqual(self.log.read_text(), "private log\n")
        self.invoke("metrics",status=2)


    def test_busy_or_unresolvable_ledger_does_not_change_results(self):
        self.invoke("tracks")
        with self.log.open("r") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            _, err = self.invoke("tracks")
            self.assertIn("could not be recorded", err)
        out, err = self.invoke("--metrics-path","~nonexistent-emergence-account-xyz/metrics","tracks")
        self.assertIn("tracks", json.loads(out))
        self.assertIn("could not be recorded", err)
