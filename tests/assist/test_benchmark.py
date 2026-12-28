"""Accounting and CLI smoke tests. Session fixtures contain no live transcripts."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools.assist import main, benchmark


class BenchmarkTests(unittest.TestCase):
    def invoke(self, *args, status=0):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            self.assertEqual(main(list(map(str, args))), status, stream.getvalue())
        return json.loads(stream.getvalue())

    def test_usage(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td)/"a.jsonl"
            b = Path(td)/"b.jsonl"
            def write(path, counters):
                path.write_text(json.dumps({"type":"event_msg","payload":{
                    "type":"token_count","info":{"total_token_usage":counters}}})+"\n")
            write(a, dict(input_tokens=400,cached_input_tokens=200,output_tokens=20))
            write(b, dict(input_tokens=250,cached_input_tokens=20,output_tokens=40))
            t = self.invoke("sessions","--pair",a,b)
            self.assertEqual(t["reduction_pct"]["input_tokens"],37.5)
            self.assertEqual(t["reduction_pct"]["uncached_input_tokens"],-15.0)
            self.assertNotIn("total_tokens", t["reduction_pct"])
            self.assertNotIn(str(a), str(t))
            self.invoke("sessions","--pair",a,a,status=2)
            write(b, {})
            t = self.invoke("sessions","--pair",a,b)
            self.assertNotIn("input_tokens", t["reduction_pct"])

    def test_reject_shared_session_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td)/"a.jsonl"
            b = Path(td)/"b.jsonl"
            a.write_text(json.dumps({"type":"session_meta","payload":{"id":"fixture"}})+"\n")
            b.write_text(a.read_text()+"{}\n")
            self.invoke("sessions","--pair",a,b,status=2)

    def test_follow_and_diagnose_exit(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td)/"a.csv"
            b = Path(td)/"b.csv"
            a.write_text("seed,tick,agent,energy\n1,0,1,7\n")
            b.write_text(a.read_text()[:-2]+"8\n")
            self.assertFalse(self.invoke("diagnose",a,b,status=1)["ok"])
            self.assertTrue(self.invoke("diagnose",a,a)["ok"])
            (Path(td)/"status.json").write_text('{"state":"complete"}')
            self.assertEqual(self.invoke("watch", td, "--follow")["outer"]["state"],"complete")

    def test_zero_baseline(self):
        self.assertIsNone(benchmark.percent(0, 0))
