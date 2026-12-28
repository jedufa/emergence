"""Alert retention and fault isolation on synthetic read-only status sources."""
from contextlib import closing, redirect_stderr, redirect_stdout
import fcntl
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools.assist import ROOT, diagnose, main, tracks


class Observation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.snapshot = self.root/"snapshot.json"
        self.cpu, self.gpu = self.root/"cpu", self.root/"gpu"
        self.cpu.mkdir()
        self.gpu.mkdir()
        self.status = self.gpu/"status.json"
        self.status.write_text('{"state":"complete","completed":12,"total":12}')
        (self.gpu/".lock").touch()

    def command(self, *args, status=0):
        output = io.StringIO()
        with patch.dict(os.environ, EIEL_ASSIST_METRICS=""), redirect_stdout(output), redirect_stderr(output):
            self.assertEqual(main(list(map(str, args))), status, output.getvalue())
        return json.loads(output.getvalue())

    def ledger(self, count):
        from examples.research.duet.autopilot.consult.ledger import SCHEMA, event
        path = self.cpu/"manager.sqlite"
        with closing(sqlite3.connect(path)) as db:
            db.executescript(SCHEMA)
            for i in range(count):
                event(db, "test", str(i), private="never-return")
            db.commit()
        return path

    def test_paginated_events_beyond_first_hundred_are_visible(self):
        from examples.research.duet.autopilot.consult.ledger import event
        path = self.ledger(102)
        command = ["tracks", "--cpu", self.cpu, "--gpu", self.gpu]
        old = self.command(*command)
        self.snapshot.write_text(json.dumps(old))
        poll = self.command(*command, "--since", self.snapshot)
        self.assertFalse(poll["changed"])
        page = poll["tracks"]["cpu"][0]["native"]
        self.assertEqual((page["cursor"], page["latest_cursor"]), (100, 102))
        self.assertIn("--after 100", page["next_page"])
        with closing(sqlite3.connect(path)) as db:
            event(db, "stopped", reason="writer_exit", private="never-return")
            db.commit()
        original = path.read_bytes()
        current = self.command(*command, "--since", self.snapshot)
        self.assertTrue(current["changed"])
        now = current["tracks"]["cpu"][0]["native"]
        self.assertEqual(now["event_counts"], page["event_counts"])
        self.assertEqual(now["latest_cursor"], 103)
        tail = self.command("--full", "watch", self.cpu, "--after", now["cursor"])
        self.assertEqual([r["seq"] for r in tail["events"]], [101, 102, 103])
        self.assertEqual(tail["events"][-1]["reason"], "writer_exit")
        self.assertNotIn("never-return", json.dumps([tail, current]))
        self.assertEqual(tail["cursor"], tail["latest_cursor"])
        self.assertFalse(tail["more"])
        self.assertNotIn("next_page", tail)
        self.command("watch", self.cpu, "--after", 104, status=2)
        self.assertEqual(path.read_bytes(), original)

    def test_corrupt_supervisor_detail_does_not_hide_gpu(self):
        path = self.ledger(1)
        with closing(sqlite3.connect(path)) as db:
            db.execute("UPDATE events SET detail = 'null'")
            db.commit()
        original = path.read_bytes()
        error = self.command("watch", self.cpu, status=2)
        self.assertEqual(error["error"], "ValueError")
        report = self.command("--full", "tracks", "--cpu", self.cpu, "--gpu", self.gpu)["tracks"]
        self.assertEqual(report["cpu"][0]["availability"], "unavailable")
        self.assertEqual(report["gpu"][0]["progress"]["completed"], 12)
        self.assertEqual(path.read_bytes(), original)

    def test_latest_cursor_and_page_use_one_read_snapshot(self):
        from examples.research.duet.autopilot.consult import report
        from examples.research.duet.autopilot.consult.ledger import event
        path = self.ledger(1)
        status = report.status

        def append_after_read(db, after):
            page = status(db, after=after)
            event(writer, "stopped")
            writer.commit()
            return page

        with closing(sqlite3.connect(path)) as writer:
            writer.execute("PRAGMA journal_mode=WAL")
            with patch.object(report, "status", side_effect=append_after_read):
                page = diagnose.consultation(self.cpu, 0, False)
            self.assertEqual((page["cursor"], page["latest_cursor"]), (1, 1))
            tail = diagnose.consultation(self.cpu, page["cursor"], False)
            self.assertEqual(tail["latest_cursor"], 2)
            self.assertEqual(tail["event_counts"], {"stopped": 1})

    def test_unserializable_native_fields_and_corrupt_status_are_isolated(self):
        (self.cpu/"plan.json").write_text("{}")
        for value in (float("inf"), "\ud800"):
            native = dict(surveyed=1, planned=2, phase="survey", completed_origins=0, extra=value)
            with patch.object(tracks, "_native", return_value=native):
                report = self.command("tracks", "--cpu", self.cpu, "--gpu", self.gpu)["tracks"]
            self.assertEqual(report["cpu"][0]["availability"], "unavailable")
            self.assertEqual(report["gpu"][0]["progress"]["completed"], 12)
        bad = self.root/"damaged"
        bad.mkdir()
        for fields in ('"stage":NaN', '"x":1e309', '"error":{}', '"state":"complete"', '"in_flight":1',
                       '"completed":2,"total":1'):
            (bad/"status.json").write_text('{"state":"complete",'+fields+'}')
            rows = self.command("tracks", "--gpu", bad, "--gpu", self.gpu)["tracks"]["gpu"]
            self.assertEqual([r["availability"] for r in rows], ["unavailable", "reported"])

    def test_nonregular_lock_cannot_hang_monitoring(self):
        bad = self.root/"damaged"
        bad.mkdir()
        (bad/"status.json").write_text('{"state":"running"}')
        os.mkfifo(bad/".lock")
        job = subprocess.run([sys.executable, "-BS", "-m", "tools.eiel", "assist", "tracks",
                              "--gpu", bad, "--gpu", self.gpu], cwd=ROOT, timeout=10,
                             env={**os.environ, "EIEL_ASSIST_METRICS": ""}, capture_output=True, check=True)
        rows = json.loads(job.stdout)["tracks"]["gpu"]
        self.assertEqual([r["availability"] for r in rows], ["unavailable", "reported"])

    def test_failed_or_interrupted_restart_emits_existing_alert(self):
        for state in ("failed", "paused", "running"):
            self.status.write_text(json.dumps(dict(state=state)))
            self.snapshot.write_text(json.dumps(diagnose.watch(self.gpu)))
            for mode in ([], ["--follow"], ["--brief"]):
                report = self.command("watch", self.gpu, "--since", self.snapshot, *mode)
                self.assertFalse(report["changed"])
                self.assertEqual(report["outer"]["state"], state)

    def test_follow_emits_unchanged_worker_alert_only_once(self):
        (self.gpu/"manifest.json").write_text("{}")
        self.status.write_text('{"state":"running","wave":1,"stage":"A14"}')
        child = self.gpu/"wave-001/A14/run"
        child.mkdir(parents=True)
        (child/"status.json").write_text(json.dumps(dict(state="running", updated=time.time()-3600)))
        polls = []

        def advance(_):
            polls.append(1)
            if len(polls) == 2:
                self.status.write_text('{"state":"stopped"}')

        with (self.gpu/".lock").open("rb") as outer, (child/".lock").open("wb") as inner:
            for lock in (outer, inner):
                fcntl.flock(lock, fcntl.LOCK_EX)
            previous = diagnose.watch(self.gpu)
            self.assertTrue(diagnose.watch(self.gpu, since=previous)["worker"]["stale"])
            with patch.object(diagnose.time, "sleep", side_effect=advance):
                reports = list(diagnose.follow(self.gpu, since=previous))
        self.assertEqual([r["changed"] for r in reports], [False, True])
        self.assertTrue(reports[0]["worker"]["stale"])
        self.assertEqual(reports[1]["outer"]["state"], "stopped")

    def test_identical_observations_do_not_claim_native_audit(self):
        from examples.research.duet.experience.cuda import backend
        path = self.root/"identical.csv"
        case = "1 0 0 0 0 1 1"
        row = case.split() + ["0"]*(len(backend.COLUMNS)-len(backend.INPUT))
        path.write_bytes(backend.HEADER + (",".join(row)+"\n").encode())
        with self.assertRaisesRegex(ValueError, "development"):
            backend.validate([case], path.read_bytes())
        report = diagnose.compare(path, path)
        self.assertTrue(report["same_observations"])
        self.assertIn("model invariants and provenance unaudited", report["scope"])
