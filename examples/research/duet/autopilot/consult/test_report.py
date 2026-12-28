"""Read-only operator views and honest measurements with and without a provider."""
import json
import sqlite3
import time
import unittest

from consult.ledger import SCHEMA, event, initialize
from consult.report import status


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        initialize(self.db, dict(first=20, n=2, index=5, campaigns=1, engine="e", policy="p",
                                 extra_ticks=100, provider="/private/config"))
        self.now = time.time()

    def test_idle_cursor(self):
        for i in range(102):
            event(self.db, "test", str(i), path="/private", reason="safe_code")
        self.db.execute("PRAGMA query_only=ON")
        first = status(self.db)
        self.assertEqual(first["runs"], {"ready": 2})
        self.assertEqual(first["reserved_ticks"], 2 * 86400 + 8 * 345600)
        self.assertEqual(first["remaining_ticks"], 100)
        self.assertEqual(first["next"]["runnable"], "base0000-survey")
        self.assertEqual(first["consultations"]["attempts"], 0)
        self.assertTrue(first["more"])
        self.assertEqual(first["cursor"], 100)
        page = status(self.db, after=first["cursor"])
        self.assertEqual([e["seq"] for e in page["events"]], [101, 102, 103])
        self.assertFalse(page["more"])
        self.assertNotIn("private", json.dumps(first))
        self.assertEqual(status(self.db, after=103)["cursor"], 103)
        for args in ((-1, 1), (10, 0)):
            with self.assertRaises(ValueError):
                status(self.db, *args)

    def test_usage(self):
        question = json.dumps(dict(question="Why?", reason="Failed control"))
        self.db.execute("INSERT INTO questions VALUES('q','f','run',0,?)", (question,))
        self.db.execute("""INSERT INTO requests(id,question,state,body,deadline)
                           VALUES('req','q','active',?,?)""",
                        (json.dumps(dict(raw_bytes=4000)), self.now + 1800))
        for i, state in enumerate(["failed", "running", "stale"]):
            then = self.now - (10 if i != 2 else 8 * 86400)
            self.db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (f"test{i}", "req", "local", then, then, None if i == 1 else then + 4,
                             state, '"é"', b"private", None if i else
                             json.dumps(dict(input_tokens=42, output_tokens=7, thread_id="private"))))
        report = status(self.db)
        self.assertEqual(report["active"][0]["question"], "Why?")
        self.assertEqual(report["consultations"]["attempts"], 2)
        self.assertGreaterEqual(report["consultations"]["seconds"], 14)
        self.assertEqual(report["consultations"]["known_tokens"]["input_tokens"], 42)
        self.assertIsNone(report["consultations"]["input_tokens"])
        self.assertEqual(report["comparison"]["paired_requests"], 1)
        self.assertEqual(report["comparison"]["raw_bytes"], 4000)
        self.assertEqual(report["comparison"]["dossier_bytes"], 8)
        self.assertNotIn("private", json.dumps(report))

    def test_weekly(self):
        body = dict(fresh=True, target=[1] * 7, source="s", counts={"selected": 2},
                    exclusions={}, needs_targeted_protocol=False,
                    origins=[dict(losses=2, contradictions=0), dict(losses=0, contradictions=0)])
        self.db.execute("INSERT INTO claims VALUES('a',?,'sig','local_repeatability',?)",
                        (self.now, json.dumps(body)))
        self.db.execute("INSERT INTO claims VALUES('b',?,'sig','unresolved',?)",
                        (self.now - 8 * 86400, json.dumps(body)))
        self.db.execute("INSERT INTO spend VALUES(NULL,'a',?,10,3,?)", (self.now - 10, self.now))
        self.db.execute("INSERT INTO evidence VALUES('a','sha',?)",
                        (json.dumps(dict(summary=dict(starts=20), questions=[], evidence="private")),))
        event(self.db, "audit", "a")
        report = status(self.db)
        self.assertEqual(report["last_audit"], "a")
        self.assertEqual(report["weekly"]["verdicts"], {"local_repeatability": 1})
        self.assertEqual(report["weekly"]["single_origin_runs"], ["a"])
        self.assertEqual(report["weekly"]["worker_slot_seconds"], 30)
        self.assertEqual(report["latest_evidence"][0]["summary"]["starts"], 20)
        self.assertNotIn("private", json.dumps(report))
