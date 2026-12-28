"""Offline diagnostic tests on published controls and synthetic failures."""
import csv
import fcntl
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from tools.assist import diagnose


class Diagnostics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = self.root/"a.csv", self.root/"b.csv"
        self.header = "seed,tick,agent,energy,terrain_cost\n"

    def test_trace_first_observed_sorted_and_relationship(self):
        rows = [(9, 8, 2, 8, 4), (7, 3, 1, 5, 2)] + [(6, 3, i, 9, 1 + i % 4) for i in range(108)]
        self.a.write_text(self.header+"".join(f"{s},{t},{a},{e},{c}\n" for s,t,a,e,c in rows))
        self.b.write_text(self.header+"".join(f"{s},{t},{a},{e+c},{c}\n" for s,t,a,e,c in reversed(rows)))
        r = diagnose.compare(self.a, self.b)
        self.assertEqual(r["first"]["key"], dict(seed=6, tick=3, agent=0))
        self.assertEqual(r["first"]["changes"], dict(energy=["9", "10"]))
        self.assertEqual(r["counts"]["changed"], 110)
        self.assertEqual(r["first_observed_group"]["affected_agents"], 108)
        self.assertEqual(len(r["first_observed_group"]["agents"]), 8)
        self.assertEqual(r["terrain_check"]["positive_cost_equals_energy_excess"], 108)
        self.assertEqual(r["terrain_check"]["energy_changes"], 108)
        self.assertEqual(len(diagnose.compare(self.a, self.b, full=True)["first_observed_group"]["agents"]), 108)

    def test_trace_scope_mismatch_and_absent_agents(self):
        self.a.write_text(self.header+"7,4,0,9,1\n7,4,1,7,3\n7,4,2,6,3\n")
        self.b.write_text(self.header+"7,4,0,10,1\n7,4,1,9,3\n7,4,3,6,3\n")
        r = diagnose.compare(self.a, self.b)
        self.assertEqual(r["counts"], dict(changed=2, missing=1, extra=1))
        self.assertEqual(r["terrain_check"], dict(positive_cost_equals_energy_excess=1, energy_changes=2))
        self.assertNotIn("next", r)

    def test_reject_invalid_coverage(self):
        self.a.write_text(self.header+"1,2,3,4,5\n")
        for data in ("", "1,2,3,4,5\n1,2,3,4,5\n", "1,2,3,4\n", "0,bad,3,4,5\n"):
            self.b.write_text(self.header+data)
            with self.assertRaises(ValueError):
                diagnose.compare(self.a, self.b)

    def test_archive_and_native_mismatch(self):
        from examples.research.duet.experience.cuda import backend
        archive = Path(backend.__file__).with_name("archive.json")
        rows = [r["row"].split() for r in json.loads(archive.read_bytes())["results"]]
        self.a.write_bytes(backend.HEADER)
        with self.a.open("a", newline="") as out:
            csv.writer(out).writerows(rows)
        self.b.write_bytes(backend.HEADER)
        with self.b.open("a", newline="") as out:
            csv.writer(out).writerows(reversed(rows))
        r = diagnose.compare(self.a, self.b)
        self.assertTrue(r["same_observations"])
        self.assertEqual(r["counts"]["shifted"], 18)
        self.assertFalse(r["ok"])
        expected = rows[0]
        actual = expected[:-1]+[str(int(expected[-1]) + 1)]
        with self.b.open("w", newline="") as out:
            csv.writer(out).writerows([["engine", *backend.COLUMNS],
                                       ["GPU", *actual], ["reference", *expected]])
        mismatch = diagnose.compare(self.b)
        self.assertFalse(mismatch["ok"])
        self.assertEqual(mismatch["first"]["changes"], {"final_hash": [expected[-1], actual[-1]]})
        self.assertEqual(mismatch["first"]["replay_case"], " ".join(expected[:7]))
        self.assertNotIn("tick", mismatch["first"]["key"])

    def test_cpu_replay_of_corrupted_archive_row(self):
        from types import SimpleNamespace
        from examples.research.duet.experience.cuda import backend
        archive = Path(backend.__file__).with_name("archive.json")
        original = next(row for row in json.loads(archive.read_bytes())["results"]
                        if row["case"][:4] == [3950000034, 0, 0, 0])
        expected = original["row"].split()
        with self.a.open("w", newline="") as out:
            csv.writer(out).writerows([["engine", *backend.COLUMNS],
                                       ["GPU", *expected[:-1], str(int(expected[-1])+1)],
                                       ["reference", *expected]])
        dest = self.root/"reproduction"
        args = SimpleNamespace(expected=self.a, actual=None, full=False, replay_cpu=dest)
        result = diagnose._diagnose(args)
        self.assertFalse(result["ok"])
        self.assertEqual(result["cpu_replay"]["observed"], {"final_hash": expected[-1]})
        self.assertEqual(result["cpu_replay"]["frames"]["state.end"], original["end_sha256"])
        self.assertEqual(result["cpu_replay"]["frames"]["state.entry"], original["entry_sha256"])
        self.assertEqual((dest/"reference.csv").read_bytes(),
                         backend.HEADER + (",".join(expected)+"\n").encode())
        with self.assertRaises(FileExistsError):
            diagnose._diagnose(args)

    def test_native_supervisor_readonly_cursor(self):
        import sqlite3
        from contextlib import closing
        from examples.research.duet.autopilot.consult.ledger import SCHEMA, event, initialize
        path = self.root/"manager.sqlite"
        with closing(sqlite3.connect(path)) as db:
            db.row_factory = sqlite3.Row
            db.executescript(SCHEMA)
            initialize(db, dict(first=20, n=2, index=5, campaigns=1, engine="e", policy="p",
                                extra_ticks=100, provider="private-test"))
            for i in range(102):
                event(db, "test", str(i), path="private-test", reason="safe_code")
            db.commit()
        snapshot = path.read_bytes()
        first = diagnose.consultation(self.root, 0, False)
        self.assertEqual(first["runs"], {"ready": 2})
        self.assertTrue(first["more"])
        self.assertNotIn("private-test", json.dumps(first))
        last = diagnose.consultation(self.root, first["cursor"], False)
        self.assertEqual(last["event_counts"], {"test": 3})
        self.assertFalse(last["more"])
        self.assertEqual(snapshot, path.read_bytes())

    def test_live_and_stale_status(self):
        root = self.root
        status = root/"status.json"
        status.write_text(json.dumps(dict(state="running", updated=time.time()-60, completed=64, total=512)))
        with (root/".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            initial = diagnose.watch(root)
            self.assertTrue(initial["outer"]["writer_lock"])
            self.assertNotIn("stale", initial["outer"])
            previous = root/"previous.json"
            previous.write_text(json.dumps(initial))
            brief = diagnose.watch(root, since=previous)
            self.assertFalse(brief["changed"])
            self.assertNotIn("outer", brief)
            previous.write_text(json.dumps(brief))
            changed = diagnose.watch(root, since=previous, stale_seconds=10)
            self.assertTrue(changed["changed"])
            self.assertTrue(changed["outer"]["stale"])
            (root/"STOP").touch()
            self.assertTrue(diagnose.watch(root)["outer"]["stop_requested"])
        self.assertTrue(diagnose.watch(root)["outer"]["interrupted"])

    def test_follow_emits_changes_and_stops(self):
        root = self.root
        status = root/"status.json"
        status.write_text(json.dumps(dict(state="rehearsing")))
        manifest = root/"manifest.json"
        manifest.write_text(json.dumps(dict(started=None, deadline=None)))
        samples = []
        def tick(_):
            samples.append("poll")
            if len(samples) == 2:
                manifest.write_text(json.dumps(dict(started=12000, deadline=13000)))
                status.write_text(json.dumps(dict(state="stopped", committed_rows=0)))
        with (root/".lock").open("w") as lock, patch.object(diagnose.time, "sleep", side_effect=tick):
            fcntl.flock(lock, fcntl.LOCK_EX)
            results = list(diagnose.follow(root, interval=1, duration=5))
        self.assertEqual(len(samples), 2)
        self.assertEqual([r["outer"]["state"] for r in results], ["rehearsing", "stopped"])
        self.assertTrue(results[-1]["changed"])

    def test_follow_timeout_is_read_only(self):
        (self.root/"status.json").write_text(json.dumps({"state": "running"}))
        with patch.object(diagnose.time, "monotonic", side_effect=[0, 0, 2]), patch.object(diagnose.time, "sleep") as sleep:
            results = list(diagnose.follow(self.root, interval=10, duration=2))
        sleep.assert_called_once_with(2)
        self.assertEqual(len(results), 1)
        self.assertFalse((self.root/"STOP").exists())
        with self.assertRaises(ValueError):
            list(diagnose.follow(self.root, interval=0))

    def test_overnight_rehearsal_worker_and_failure(self):
        root = self.root
        (root/".lock").touch()
        (root/"manifest.json").write_text("{}")
        (root/"status.json").write_text(json.dumps(dict(state="rehearsing")))
        self.assertTrue(diagnose.watch(root)["outer"]["interrupted"])
        (root/"status.json").write_text(json.dumps(dict(state="running", stage="A28", wave=4)))
        run = root/"wave-004/A28/run"
        run.mkdir(parents=True)
        (run/"status.json").write_text(json.dumps(dict(state="failed", completed=128, error="allocation")))
        r = diagnose.watch(root)
        self.assertEqual(r["worker"]["completed"], 128)
        self.assertEqual(r["worker"]["error"], "allocation")
        self.assertIn("failure", r["next"])
        self.assertFalse((run/".lock").exists())


if __name__ == "__main__":
    unittest.main()
