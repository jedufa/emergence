"""Linux process, checkpoint and restart tests. Uses a test double, never CUDA."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


class Backend:
    @staticmethod
    def source_id():
        return os.environ.get("TEST_SOURCE", "original")

    @staticmethod
    def read_plan(path):
        values = path.read_text().splitlines()
        if not values:
            raise ValueError("empty plan")
        return values

    @staticmethod
    def prepare(work, device, max_width, cases):
        if os.environ.get("TEST_FAIL") == "build":
            raise ValueError("startup failure")
        info = dict(width=max_width, k=1)
        return info, info

    @staticmethod
    def run_batch(session, cases, start):
        with Path("starts").open("a") as out:
            print(start, file=out)
        if os.environ.get("TEST_FAIL") == "hold" and not start:
            while not Path("release").exists():
                time.sleep(0.01)
        if os.environ.get("TEST_FAIL") == "batch" and start:
            raise RuntimeError("batch failure")
        session["last_batch"] = dict(world_ticks=len(cases), cpu_spot=start)
        return ("case\n" + "\n".join(cases) + "\n").encode()

    @staticmethod
    def validate(cases, payload):
        if payload.decode().splitlines() != ["case", *cases] or os.environ.get("TEST_FAIL") == "check":
            raise ValueError("bad output")

    @staticmethod
    def world_ticks(payload):
        return len(payload.splitlines()) - 1


def child():
    sys.modules["backend"] = Backend
    import campaign
    campaign.DISK_RESERVE = 0
    if os.environ.get("TEST_FAIL") == "published":
        campaign.Campaign.advance = lambda *_: os._exit(51)
    if os.environ.get("TEST_FAIL") == "staging":
        write = campaign.write

        def interrupted(path, data):
            write(path, data)
            if path.name == "results.csv":
                os._exit(52)

        campaign.write = interrupted
    campaign.main(sys.argv[2:])


class TestCampaign(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.root = self.work / "run"
        self.plan = self.work / "plan.txt"
        self.plan.write_text("a\nb\nc\nd\ne\n")
        self.launch = ("--plan", self.plan, "--max-width", "2")

    def invoke(self, *args, error=None, **env):
        result = subprocess.run([sys.executable, "-BS", Path(__file__).resolve(), "child",
                                 "--root", self.root, *args], cwd=self.work, text=True,
                                capture_output=True, timeout=10, env={**os.environ, **env})
        if error is None:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
        return result.stdout

    def status(self):
        return json.loads(self.invoke("--status"))

    def wait_for(self, condition):
        until = time.monotonic() + 5
        while not condition():
            if time.monotonic() >= until:
                self.fail("worker did not reach expected state")
            time.sleep(0.01)

    def verify_complete(self, starts):
        self.assertEqual((self.work / "starts").read_text().splitlines(), starts)
        report = json.loads(self.invoke("--verify"))
        self.assertEqual(report["completed"], report["total"])
        self.assertEqual(report["world_ticks"], 5)
        self.assertEqual(self.status()["state"], "complete")
        self.assertFalse(self.status()["active"])

    def test_explicit_plan_and_tamper_checks(self):
        self.invoke(error="requires --plan")
        self.invoke(*self.launch)
        self.invoke("--detach", TEST_FAIL="build")
        self.verify_complete(["0", "2", "4"])
        self.plan.write_text("other\n")
        self.invoke(*self.launch, error="Plan mismatch")
        self.invoke(TEST_SOURCE="changed", error="Source changed")
        self.invoke("--verify", TEST_FAIL="check", error="bad output")
        folders = sorted((self.root / "chunks").iterdir())
        for path, error in ((folders[0] / "results.csv", "Corrupted results"),
                            (folders[1] / "receipt.json", "corrupted receipt"),
                            (next(self.root.glob("launch-*.json")), "provenance mismatch"),
                            (self.root / "inputs/plan.txt", "Plan mismatch")):
            saved = path.read_bytes()
            path.write_bytes(saved + b" ")
            self.invoke(error=error)
            path.write_bytes(saved)
        folders[1].rename(self.work / "middle")
        self.invoke("--verify", error="Gap")
        (self.work / "middle").rename(folders[1])
        folders[2].rename(self.work / "tail")
        self.invoke(error="committed batches are missing")

    def test_detach_lock_stop_and_width_change(self):
        self.invoke(*self.launch, "--detach", TEST_FAIL="hold")
        try:
            self.wait_for(lambda: (self.work / "starts").exists())
            self.assertTrue(self.status()["active"])
            self.invoke(*self.launch, error="locked")
            self.invoke("--verify", error="locked")
            self.invoke("--stop")
            self.assertTrue(self.status()["stop_requested"])
        finally:
            (self.work / "release").touch()
        self.wait_for(lambda: not self.status()["active"])
        self.assertEqual(self.status()["state"], "paused")
        self.assertEqual(self.status()["completed"], 2)
        self.plan.unlink()
        self.invoke("--max-width", "3")
        self.verify_complete(["0", "2"])

    def test_killed_worker_repeats_only_inflight_batch(self):
        self.invoke(*self.launch, "--detach", TEST_FAIL="hold")
        try:
            self.wait_for(lambda: (self.work / "starts").exists())
            os.kill(self.status()["pid"], signal.SIGKILL)
        finally:
            (self.work / "release").touch()
        self.wait_for(lambda: not self.status()["active"])
        self.assertEqual(self.status()["state"], "interrupted")
        self.invoke(*self.launch)
        self.verify_complete(["0", "0", "2", "4"])

    def test_failure_retention(self):
        self.invoke(*self.launch, "--detach", TEST_FAIL="build", error="Startup failed")
        self.assertEqual(self.status()["error"], "startup failure")
        self.invoke(TEST_FAIL="check", error="bad output")
        self.assertEqual(self.status()["completed"], 0)
        self.invoke(*self.launch, TEST_FAIL="batch", error="batch failure")
        self.assertEqual(self.status()["completed"], 2)
        self.assertEqual(len(list(self.root.glob("work-*/failure.txt"))), 3)
        self.invoke(*self.launch)
        self.verify_complete(["0", "0", "2", "2", "4"])

    def test_interrupt_halfway_through_commit(self):
        self.invoke(*self.launch, TEST_FAIL="staging", error="")
        self.assertEqual(json.loads(self.invoke("--verify"))["completed"], 0)
        self.assertTrue(list((self.root / "chunks").glob(".pending-*")))
        self.invoke(*self.launch)
        self.verify_complete(["0", "0", "2", "4"])

    def test_interrupt_after_rename_before_status(self):
        self.invoke(*self.launch, TEST_FAIL="published", error="")
        self.assertEqual(self.status()["completed"], 0)
        self.assertEqual(json.loads(self.invoke("--verify"))["completed"], 2)
        self.invoke(*self.launch)
        self.verify_complete(["0", "2", "4"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        child()
    else:
        unittest.main()
