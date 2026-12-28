"""Filesystem tests on disposable data only. No native simulation or network."""
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from reliability import AuditMiss, BudgetExceeded, Journal, JournalError

HERE = Path(__file__).resolve().parent
DESIGN = {"campaign": "tiny", "revision": 1}


def snapshot(path):
    return {f.name: (f.stat().st_mtime_ns, f.read_bytes()) for f in path.iterdir()}


class TestJournal(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "ledger"

    def journal(self, **kw):
        return Journal(self.path, DESIGN, 4, **kw)

    def test_graph(self):
        with self.journal() as db:
            self.assertEqual((db.used, db.remaining), (0, 4))
            v = db.run("a/b", 3, [], "start", lambda: {"v": [5]})
            v["v"].append(10)
            self.assertEqual(db.get("a/b"), {"v": [5]})
            self.assertEqual(db.run("a/b", 3, [], "start", self.fail), {"v": [5]})
            db.run("b", 1, ["a/b"], "compare", lambda: {"x": db.get("a/b")["v"][0]})
            db.run("report", 0, ["a/b", "b"], "summarize", dict)
            self.assertEqual(db.keys(), ["a/b", "b", "report"])
            self.assertEqual((db.used, db.remaining), (4, 0))
            with self.assertRaises(BudgetExceeded):
                db.run("c", 1, [], "no space", self.fail)
        with self.journal() as db:
            self.assertEqual((db.used, db.remaining), (4, 0))
            self.assertEqual(db.get("b"), {"x": 5})
            with self.assertRaises(KeyError):
                db.get("no")

    def test_plan_and_design(self):
        with self.journal() as db:
            db.run("a", 1, [], "why", dict)
            db.run("b", 1, ["a"], "why", dict)
            for args in [("b", 2, ["a"], "why"), ("b", 1, [], "why"), ("a", 1, [], "new"),
                         ("c", 0, ["c"], "why"), ("c", 1, ["a","a"], "why"),
                         ("d", -1, [], "why"), ("d", True, [], "why")]:
                with self.assertRaises(JournalError):
                    db.run(*args, self.fail)
        for args in ((DESIGN, 5), ({"revision": 2}, 4)):
            with self.assertRaises(JournalError), Journal(self.path, *args):
                self.fail()

    def test_failure_retry(self):
        def boom():
            raise RuntimeError("test")
        with self.journal() as db:
            with self.assertRaises(RuntimeError):
                db.run("a", 3, [], "why", boom)
            self.assertEqual(db.pending(), ["a"])
            self.assertEqual(db.failures()[0]["message"], "test")
            self.assertEqual((db.used, db.remaining), (0, 1))
            with self.assertRaises(JournalError):
                db.run("a", 2, [], "why", self.fail)
            with self.assertRaises(BudgetExceeded):
                db.run("b", 2, [], "no", self.fail)
            db.run("b", 1, [], "ok", dict)
        with self.journal() as db:
            self.assertEqual(db.pending(), ["a"])
            db.run("a", 3, [], "why", dict)
        with self.journal(readonly=True) as db:
            self.assertEqual(db.pending(), [])
            self.assertEqual(db.keys(), ["b", "a"])
            self.assertEqual(db.failures()[0]["status"], "failed")
            self.assertEqual((db.used, db.remaining), (4, 0))

    def test_bad_output(self):
        with self.journal() as db:
            for bad in ([1], {2: 3}, {"v": float("nan")}):
                with self.assertRaises(ValueError):
                    db.run("x", 4, [], "why", lambda: bad)
            db.run("x", 4, [], "why", lambda: {"v": 1})
            self.assertEqual((db.used, db.remaining), (4, 0))
            self.assertEqual(len(db.failures()), 3)

    def test_audit_and_locks(self):
        with self.assertRaises(FileNotFoundError), self.journal(readonly=True):
            self.fail()
        self.assertFalse(self.path.exists())
        with self.journal() as db:
            db.run("a", 1, [], "why", dict)
            for ro in (False, True):
                with self.assertRaises(BlockingIOError), self.journal(readonly=ro):
                    self.fail()
        original = snapshot(self.path)
        with self.journal(readonly=True) as db, self.journal(readonly=True):
            with self.assertRaises(BlockingIOError), self.journal():
                self.fail()
            with self.assertRaises(AuditMiss):
                db.run("missing", 2, [], "why", self.fail)
            self.assertEqual(db.run("a", 1, [], "why", self.fail), {})
        self.assertEqual(original, snapshot(self.path))

    def test_corruption(self):
        with self.journal() as db:
            db.run("a", 1, [], "why", lambda: {"answer": "known"})
            data = self.path / "000000000002.json"
            original = data.read_bytes()
            data.write_bytes(original.replace(b'known', b'other'))
            with self.assertRaises(JournalError):
                db.run("a", 1, [], "why", self.fail)
        with self.assertRaises(JournalError), self.journal():
            self.fail()
        data.unlink()
        with self.assertRaises(JournalError), self.journal():
            self.fail()
        data.write_bytes(original)
        (self.path / "000000000001.json").unlink()
        with self.assertRaises(JournalError), self.journal():
            self.fail()

    def test_real_kill(self):
        # The child signals only after its start record and reservation are durable.
        code = """
import json, sys, time
from pathlib import Path
from reliability import Journal
def wait():
    print('started', flush=True)
    time.sleep(20)
    return {}
with Journal(Path(sys.argv[1]), json.loads(sys.argv[2]), 4) as db:
    db.run('before', 1, [], 'why', dict)
    db.run('active', 3, ['before'], 'why', wait)
"""
        with subprocess.Popen([sys.executable, "-BS", "-c", code, str(self.path), json.dumps(DESIGN)],
                              cwd=HERE.parent, stdout=subprocess.PIPE, text=True) as p:
            try:
                self.assertEqual(p.stdout.readline().strip(), "started")
                with self.assertRaises(BlockingIOError), self.journal():
                    self.fail()
            finally:
                p.kill()
                p.wait(timeout=5)
        self.assertEqual(p.returncode, -signal.SIGKILL)
        with self.journal() as db:
            self.assertEqual(db.keys(), ["before"])
            self.assertEqual((db.used, db.remaining), (1, 0))
            self.assertEqual(db.failures()[0]["status"], "interrupted")
            db.run("before", 1, [], "why", self.fail)
            db.run("active", 3, ["before"], "why", lambda: {"ok": 1})
        with self.journal(readonly=True) as db:
            self.assertEqual((db.used, db.remaining), (4, 0))
            self.assertEqual(db.get("active"), {"ok": 1})

    def test_unpublished_tail(self):
        with self.journal() as db:
            db.run("a", 2, [], "why", dict)
        partial = self.path / ".journal.partial"
        partial.write_bytes(b'{"truncated"')
        before = snapshot(self.path)
        with self.journal(readonly=True) as db:
            self.assertEqual(db.keys(), ["a"])
        self.assertEqual(snapshot(self.path), before)
        with self.journal() as db:
            self.assertFalse(partial.exists())
            self.assertEqual(db.used, 2)

    def test_renamed_result_before_head(self):
        with self.journal() as db:
            # Simulate a crash after the result was fsynced, before head update.
            def break_commit():
                patcher = patch.object(db, "_save_head", side_effect=OSError("interruption"))
                patcher.start()
                self.addCleanup(patcher.stop)
                return {"finished": True}
            with self.assertRaises(OSError):
                db.run("a", 2, [], "why", break_commit)
            with self.assertRaises(JournalError):
                db.keys()
        before = snapshot(self.path)
        with self.journal(readonly=True) as db:
            self.assertEqual(db.run("a", 2, [], "why", self.fail), {"finished": True})
        self.assertEqual(before, snapshot(self.path))
        with self.journal() as db:
            self.assertEqual(db.keys(), ["a"])
            self.assertEqual(db.used, 2)
        self.assertEqual(json.loads((self.path / "journal.json").read_text())["head"]["count"], 2)


if __name__ == "__main__":
    unittest.main()
