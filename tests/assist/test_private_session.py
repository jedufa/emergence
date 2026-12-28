"""Private CLI sessions share validation without claiming task acceptance."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.assist import evaluation, main


class PrivateSessions(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name)
        self.log = self.root/"PRIVATE-ledger.jsonl"
        self.before = self.root/"PRIVATE-original.jsonl"
        self.after = self.root/"PRIVATE-revised.jsonl"
        self.before.write_text(self.session("a", 100))
        self.after.write_text(self.session("b", 50))
        self.invoke("tracks")

    @staticmethod
    def session(marker, n):
        rows = [dict(type="response_item", payload=dict(type="function_call", name="PRIVATE-tool")),
                dict(type="event_msg", payload=dict(type="token_count", info=dict(
                    total_token_usage=dict(input_tokens=n, cached_input_tokens=n//2,
                                           output_tokens=n, total_tokens=2*n))))]
        if marker:
            rows.insert(0, dict(type="session_meta", payload=dict(id="PRIVATE-"+marker)))
        return "".join(json.dumps(row)+"\n" for row in rows)

    def invoke(self, *args, status=0):
        output = io.StringIO()
        with patch.dict(os.environ, EIEL_ASSIST_METRICS=str(self.log)), \
                redirect_stdout(output), redirect_stderr(output):
            self.assertEqual(main(list(map(str, args))), status, output.getvalue())
        text = output.getvalue()
        self.assertNotIn("PRIVATE", text+self.log.read_text())
        self.assertNotIn(str(self.root), text+self.log.read_text())
        return json.loads(text)

    def pair(self, status=0):
        return self.invoke("--full", "sessions", "--pair", self.before, self.after, status=status)

    def test_bad_session_data_and_paths_are_redacted(self):
        for data in ('{"timestamp":"PRIVATE-broken-time"}\n',
                     '{"type":"session_meta","payload":["PRIVATE-record"]}\n',
                     '{"payload":{"type":"token_count","info":"PRIVATE-info"}}\n',
                     '{"type":"session_meta","payload":{"id":"a","session_id":"b"}}\n',
                     '{"timestamp":"PRIVATE-time","timestamp":null}\n',
                     self.session("b", 50).replace('"total_tokens": 100', '"total_tokens": 1'),
                     None):
            if data is None:
                self.after.unlink()
            else:
                self.after.write_text(data)
            self.pair(status=2)
            self.invoke("metrics", "--session", self.after, status=2)

    def test_last_task_without_totals_remains_unknown(self):
        for last in ({"type":"task_started"}, {"type":"token_count","info":None}):
            self.after.write_text(self.session("b", 50)+json.dumps(dict(type="event_msg", payload=last))+"\n")
            pair = self.pair()
            single = self.invoke("metrics", "--session", self.after)["session"]
            self.assertEqual(pair["details"][0]["after"], single)
            self.assertEqual(single["tool_calls"], 1)
            for key in evaluation.TOKENS:
                self.assertIsNone(single[key])
                self.assertNotIn(key, pair["reduction_pct"])

    def test_anonymous_sessions_are_descriptive_and_no_files_change(self):
        self.after.write_text(self.session(None, 50))
        original = [p.read_bytes() for p in (self.before, self.after)]
        pair = self.pair()
        self.assertEqual(pair["missing_session_ids"], 1)
        self.assertEqual(pair["reduction_pct"]["total_tokens"], 50)
        self.assertNotIn("accepted", pair)
        self.assertEqual(self.invoke("metrics", "--session", self.after)["session"]["uncached_input_tokens"], 25)
        self.assertEqual([p.read_bytes() for p in (self.before, self.after)], original)

    def test_concurrent_edit_of_prior_session_is_rejected(self):
        read = evaluation.usage

        def mutate_first(path):
            if path == self.after:
                self.before.write_text(self.session("a", 101))
            return read(path)

        with patch.object(evaluation, "usage", side_effect=mutate_first):
            self.pair(status=2)

    def test_bad_ledger_neither_disclosed_nor_extended(self):
        self.invoke("--metrics-path", self.root/"PRIVATE-missing", "metrics", status=2)
        data = self.log.read_text().replace('"status":', '"status":"pass","status":')
        self.log.write_text(data)
        self.invoke("metrics", status=2)
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(main(["--metrics-path", str(self.log), "tracks"]), 0)
        self.assertIn("could not be recorded", err.getvalue())
        self.assertNotIn("PRIVATE", err.getvalue())
        self.assertEqual(self.log.read_text(), data)
