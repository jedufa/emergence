"""Offline provider tests. No account or running model is required."""
import http.server
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from consult import broker


REQUEST = {"attempt_id": "trial-1", "question": "test-keyword"}
EVENTS = [
    dict(type="thread.started", thread_id="thread1"),
    dict(type="turn.started"),
    dict(type="item.completed", item=dict(type="agent_message", text="interim")),
    dict(type="item.completed", item=dict(type="reasoning", text="ignore")),
    dict(type="item.completed", item=dict(type="agent_message", text='{"ok":1}')),
    dict(type="turn.completed", usage=dict(input_tokens=34, output_tokens=7)),
]


def stream(events):
    return "".join(json.dumps(e) + "\n" for e in events).encode()


class BrokerTests(unittest.TestCase):
    def setUp(self):
        self.cancel = threading.Event()

    def failure(self, profile, code, timeout=1):
        with self.assertRaises(broker.BrokerError) as err:
            broker.call(profile, REQUEST, timeout, self.cancel)
        self.assertEqual(err.exception.code, code)

    def test_policy(self):
        with mock.patch.object(broker.subprocess, "Popen", side_effect=AssertionError):
            for provider in ("codex", "bridge"):
                self.failure({"provider": provider}, "external_disabled")
            self.failure({"provider": "agy", "allow_external": True}, "unsafe_transport")
            self.failure({}, "unavailable")
            for url in ("http://example.org/api/generate", "http://127.0.0.1:42/api/generate?",
                        "http://127.0.0.1:70000/api/generate"):
                self.failure(dict(provider="local", model="small", url=url), "bad_endpoint")
            self.cancel.set()
            self.failure({"provider": "codex", "allow_external": True}, "cancelled")

    def test_final_only(self):
        out, meta = broker._codex_reply(stream(EVENTS))
        self.assertEqual(out, b'{"ok":1}')
        self.assertEqual(meta, dict(thread_id="thread1", input_tokens=34, output_tokens=7))
        for events in [EVENTS[:-1], EVENTS[1:], EVENTS + [EVENTS[-1]],
                       EVENTS[:-1] + [dict(type="turn.failed")],
                       EVENTS[:2] + [dict(type="item.started", item=dict(type="command_execution"))]]:
            with self.assertRaises(broker.BrokerError):
                broker._codex_reply(stream(events))
        with self.assertRaises(broker.BrokerError):
            broker._codex_reply(b'{"type":1,"type":2}')

    def test_bound_and_reap(self):
        for command, code in [('import time; time.sleep(20)', 'timeout'),
                              ('import sys; sys.stderr.write("x"*1500000)', 'stream_limit'),
                              ('print("rate limit"); raise SystemExit(1)', 'quota'),
                              ('raise SystemExit(4)', 'worker_exit')]:
            start = time.monotonic()
            with self.assertRaises(broker.BrokerError) as err:
                broker._run([sys.executable, "-IS", "-c", command], b"x", start + .4, self.cancel, {})
            self.assertEqual(err.exception.code, code)
            self.assertLess(time.monotonic() - start, 3)

    def test_cancel_during_call(self):
        timer = threading.Timer(.1, self.cancel.set)
        timer.start()
        start = time.monotonic()
        try:
            with self.assertRaises(broker.BrokerError) as err:
                broker._run([sys.executable, "-IS", "-c", "import time; time.sleep(20)"], b"x",
                            start + 5, self.cancel, {})
            self.assertEqual(err.exception.code, "cancelled")
            self.assertLess(time.monotonic() - start, 3)
        finally:
            timer.cancel()
            timer.join()

    def test_bridge_timeout(self):
        with tempfile.TemporaryDirectory() as work:
            profile = dict(provider="bridge", allow_external=True, directory=work)
            self.failure(profile, "timeout", timeout=.05)
            self.assertFalse(any(Path(work).iterdir()))

    def test_bridge(self):
        with tempfile.TemporaryDirectory() as work:
            profile = dict(provider="bridge", allow_external=True, directory=work)
            dest = Path(work) / "trial-1.request.json"

            def respond():
                until = time.monotonic() + 2
                while not dest.exists() and time.monotonic() < until:
                    time.sleep(.01)
                staged = Path(work) / "tmp"
                staged.write_text('{"reply":42}')
                staged.replace(Path(work) / "trial-1.response.json")

            responder = threading.Thread(target=respond)
            responder.start()
            output, usage = broker.call(profile, REQUEST, 3, self.cancel)
            responder.join()
            self.assertEqual(json.loads(dest.read_bytes()), REQUEST)
            self.assertIsNone(usage["input_tokens"])
            self.assertEqual(output, b'{"reply":42}')
            self.failure(profile, "attempt_conflict")
            os.chmod(work, 0o755)
            self.failure(profile, "unsafe_directory")

    def test_loopback(self):
        requests = []
        status = 200

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(status)
                self.end_headers()
                self.wfile.write(b'{"response":"{}","done":true,"eval_count":42}')

        with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
            profile = dict(provider="local", model="small",
                           url=f"http://127.0.0.1:{server.server_port}/api/generate")
            task = threading.Thread(target=server.serve_forever)
            task.start()
            try:
                output, usage = broker.call(profile, REQUEST, 3, self.cancel)
                self.assertIn("test-keyword", requests[0]["prompt"])
                self.assertEqual(requests[0]["model"], "small")
                self.assertEqual(output, b"{}")
                self.assertEqual(usage["output_tokens"], 42)
                status = 429
                self.failure(profile, "quota")
                status = 302
                self.failure(profile, "provider_error")
            finally:
                server.shutdown()
                task.join()

    @unittest.skipUnless(shutil.which("bwrap"), "requires bubblewrap")
    def test_isolated_fake_cli(self):
        with tempfile.TemporaryDirectory() as work, mock.patch.dict(os.environ, {
            "CODEX_HOME": work, "OPENAI_API_KEY": "must-not-propagate",
        }):
            binary = Path(work) / "fake"
            binary.write_text("""#!/usr/bin/python3
import os, sys
assert '--sandbox' in sys.argv and 'read-only' in sys.argv
assert 'OPENAI_API_KEY' not in os.environ
assert not any('test-keyword' in x for x in sys.argv)
assert 'test-keyword' in sys.stdin.read()
assert os.getcwd() == '/work'
assert os.listdir('/state') == ['auth.json']
assert not os.path.exists(%r)
sys.stdout.buffer.write(%r)
""" % (work, stream(EVENTS)))
            binary.chmod(0o700)
            profile = dict(provider="codex", binary=str(binary), model="demo", allow_external=True)
            auth = Path(work) / "auth.json"
            auth.write_text('{"auth_mode":"apikey"}')
            self.failure(profile, "auth_unavailable")
            auth.write_text('{"auth_mode":"chatgpt","tokens":{"fake":1}}')
            output, usage = broker.call(profile, REQUEST, 3, self.cancel)
            self.assertEqual(output, b'{"ok":1}')
            self.assertEqual(usage["thread_id"], "thread1")
