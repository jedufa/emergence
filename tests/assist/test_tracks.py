import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from tools.assist import tracks


class Tracks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_both_missing_and_independent_failure(self):
        missing = tracks.report()["tracks"]
        self.assertEqual({k: v[0]["availability"] for k, v in missing.items()},
                         {"cpu": "not-configured", "gpu": "not-configured"})
        gpu = self.root/"gpu"
        gpu.mkdir()
        (gpu/"status.json").write_text(json.dumps(dict(state="complete", completed=12,
                                                     total=12, updated=time.time())))
        view = tracks.report([self.root/"missing"], [gpu])["tracks"]
        self.assertEqual(view["cpu"][0]["availability"], "unavailable")
        self.assertEqual(view["gpu"][0]["progress"]["completed"], 12)
        self.assertEqual(view["gpu"][0]["native"]["outer"]["state"], "complete")
        self.assertEqual(view["gpu"][0]["priority"], view["cpu"][0]["priority"])
        self.assertFalse((gpu/".lock").exists())

    def test_real_supervisor_and_gpu_peer_reports(self):
        from examples.research.duet.autopilot.consult.ledger import SCHEMA, initialize
        from contextlib import closing
        path = self.root/"manager.sqlite"
        with closing(sqlite3.connect(path)) as db:
            db.row_factory = sqlite3.Row
            db.executescript(SCHEMA)
            initialize(db, dict(first=20, n=2, index=5, campaigns=1, engine="e", policy="p",
                                extra_ticks=100, provider="private-test"))
            db.commit()
        baseline = path.read_bytes()
        gpu = self.root/"device/durable/overnight"
        gpu.mkdir(parents=True)
        (gpu/"status.json").write_text(json.dumps(dict(state="paused", updated=time.time())))
        (gpu/"manifest.json").write_text("{}")
        result = tracks.report([self.root], [self.root/"device"])["tracks"]
        self.assertEqual(result["cpu"][0]["progress"]["by_state"], {"ready": 2})
        self.assertEqual(result["gpu"][0]["adapter"], "overnight")
        self.assertNotEqual(result["cpu"][0]["progress"]["unit"], result["gpu"][0]["progress"]["unit"])
        self.assertEqual(path.read_bytes(), baseline)
        self.assertNotIn("private-test", json.dumps(result))

    def test_native_dispatch_and_no_backend_substitution(self):
        (self.root/"plan.json").write_text("{}")
        with patch.object(tracks, "_native", return_value=dict(surveyed=2, planned=4,
                              phase="survey", completed_origins=0)) as native:
            view = tracks.report([self.root], [self.root])["tracks"]
            native.assert_called_once_with(self.root, ["pilot.py"])
        self.assertEqual(view["cpu"][0]["progress"]["completed"], 2)
        self.assertEqual(view["gpu"][0]["availability"], "unavailable")

    def test_ambiguous_gpu_and_corrupt_cpu_do_not_hide_other_root(self):
        (self.root/"manager.sqlite").write_text("bad db")
        (self.root/"status.json").write_text("{}")
        gpu = self.root/"durable/vector4/run"
        gpu.mkdir(parents=True)
        (gpu/"status.json").write_text('{"state":"paused"}')
        view = tracks.report([self.root], [self.root, gpu])["tracks"]
        self.assertEqual(view["cpu"][0]["availability"], "unavailable")
        self.assertEqual(view["gpu"][0]["availability"], "unavailable")
        self.assertEqual(view["gpu"][1]["availability"], "reported")
