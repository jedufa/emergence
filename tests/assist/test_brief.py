"""Small receipts never conceal failed checks or missing supervision."""
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from tools.assist import engineering, main


class Brief(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.status = self.root/"status.json"
        (self.root/".lock").touch()
        self.snapshot = self.root/"snapshot.json"

    def invoke(self, *args, status=0):
        stream = io.StringIO()
        with redirect_stdout(stream), redirect_stderr(stream):
            self.assertEqual(main(list(map(str, args))), status, stream.getvalue())
        return json.loads(stream.getvalue())

    def test_watch_unchanged_changed_and_persistent_alerts(self):
        command = ["watch", self.root]
        for state in ("complete", "failed", "paused", "running", "stopped"):
            self.status.write_text(json.dumps(dict(state=state)))
            self.snapshot.write_text(json.dumps(self.invoke(*command)))
            response = self.invoke(*command, "--since", self.snapshot, "--brief")
            self.assertFalse(response["changed"])
            if state == "complete":
                self.assertEqual(response, {"changed": False})
            else:
                self.assertEqual(response["outer"]["state"], state)
            self.status.write_text(json.dumps(dict(state="failed",error="new issue")))
            response = self.invoke(*command, "--since", self.snapshot, "--brief")
            self.assertTrue(response["changed"])
            self.assertEqual(response["outer"]["error"], "new issue")
        self.invoke(*command, "--brief", status=2)

    def test_paired_watch_repeats_failures_and_tracks_progress(self):
        command = ["tracks", "--gpu", self.root]
        self.status.write_text('{"state":"complete","completed":12}')
        self.snapshot.write_text(json.dumps(self.invoke(*command)))
        self.assertEqual(self.invoke(*command,"--since",self.snapshot), {"changed":False})
        self.status.write_text('{"state":"failed","error":"test"}')
        report = self.invoke(*command, "--since", self.snapshot)
        self.assertTrue(report["changed"])
        self.snapshot.write_text(json.dumps(report))
        report = self.invoke(*command, "--since", self.snapshot)
        self.assertFalse(report["changed"])
        self.assertEqual(report["tracks"]["gpu"][0]["native"]["outer"]["error"], "test")
        report = self.invoke(*command, "--cpu", self.root/"unknown", "--since", self.snapshot)
        self.assertTrue(report["changed"])
        self.assertEqual(report["tracks"]["cpu"][0]["availability"], "unavailable")

    def test_cpu_lock_does_not_imply_gpu(self):
        from examples.research.duet.experience.duplication.delay.matched import study
        (self.root/"identity.json").write_text(json.dumps(study.identity()))
        command = ["tracks", "--cpu", self.root, "--gpu", self.root]
        report = self.invoke(*command)["tracks"]
        self.assertEqual(report["cpu"][0]["progress"]["total"],576)
        self.assertEqual(report["gpu"][0]["availability"], "unavailable")
        self.invoke("watch", self.root, status=2)
        case = self.root/"work-main"/"-".join(map(str,next(study.assignments())))
        case.mkdir(parents=True)
        wrong = b"unverified"
        (case/(hashlib.sha256(wrong).hexdigest()+".csv")).write_bytes(wrong)
        self.assertEqual(self.invoke(*command)["tracks"]["cpu"][0]["availability"], "unavailable")

    def test_regression_output_and_logs(self):
        logs = self.root/"checks"
        cmd = ["regress","--suite","overnight","--brief"]
        self.invoke(*cmd,status=2)
        receipt = self.invoke(*cmd,"--logs",logs)
        self.assertGreaterEqual(receipt["suites"]["overnight"],10)
        saved = json.loads((logs/"checks.json").read_bytes())
        self.assertTrue(saved["ok"])
        self.assertTrue((logs/"overnight.log").exists())
        self.invoke(*cmd,"--logs",logs,status=2)
        with patch.object(engineering,"run_suite",return_value=dict(ok=False,exit=1,tail=["error"])):
            failed = self.invoke(*cmd,"--logs",self.root/"failure",status=1)
            self.assertEqual(failed["checks"][0]["tail"],["error"])

    def test_release_verification_with_stale_head_and_existing_receipt(self):
        receipt = self.root/"revision.json"
        cmd = ["release","verify","--branch","main","--brief"]
        self.invoke(*cmd,status=2)
        head = engineering.git("rev-parse","HEAD")
        with patch.object(engineering, "destination", return_value="fixture"), patch.object(engineering, "remote_head", return_value=head):
            self.assertEqual(self.invoke(*cmd,"--receipt",receipt),{"ok":True})
            self.invoke(*cmd,"--receipt",receipt,status=2)
        original = json.loads(receipt.read_bytes())
        self.assertEqual(original["observed"],head)
        self.assertEqual(original["expected"],head)
        with patch.object(engineering, "destination", return_value="fixture"), patch.object(engineering, "remote_head", return_value="new"):
            failed = self.invoke(*cmd,"--receipt",self.root/"other.json",status=1)
            self.assertEqual(failed["observed"],"new")

    def test_bad_heartbeat_or_counts_cannot_hide_a_peer(self):
        peer = self.root/"peer"
        peer.mkdir()
        (peer/"status.json").write_text('{"state":"complete","completed":4,"total":4}')
        for bad in (dict(updated=10**400),dict(completed=2,total=512),dict(total=-1),dict(completed=True)):
            self.status.write_text(json.dumps(dict(state="complete",**bad)))
            rows = self.invoke("tracks","--gpu",self.root,"--gpu",peer)["tracks"]["gpu"]
            self.assertEqual([r["availability"] for r in rows], ["unavailable", "reported"])
            self.assertEqual(rows[1]["progress"]["completed"],4)

    def test_head_advances_during_ci(self):
        receipt = self.root/"verify.json"
        head = engineering.git("rev-parse","HEAD")
        git = engineering.git
        moved = False
        def changing(*args, **kw):
            return "a"*40 if moved and args == ("rev-parse","HEAD") else git(*args,**kw)
        def ci(*args):
            nonlocal moved
            moved = True
            return dict(ok=True)
        with patch.object(engineering,"destination",return_value="fixture"), \
                patch.object(engineering,"remote_head",return_value=head), \
                patch.object(engineering,"git",side_effect=changing), \
                patch.object(engineering,"checks_for",side_effect=ci):
            self.invoke("release","verify","--branch","main","--ci","--receipt",receipt,"--brief",status=2)
        self.assertTrue(moved)
        self.assertFalse(receipt.exists())

    def test_skip_counts_and_empty_groups(self):
        def run(suite, output):
            proc = engineering.subprocess.CompletedProcess([], 0, output)
            with patch.object(engineering.subprocess, "run", return_value=proc):
                return engineering.run_suite(suite)
        ordinary = b"Ran 3 tests in 0s\n\nOK\n"
        partial = b"Ran 3 tests in 0s\n\nOK (skipped=2)\n"
        for group in (b"Ran 0 tests in 0s\n\nOK\n", b"Ran 1 test in 0s\n\nOK (skipped=1)\n"):
            self.assertFalse(run("autopilot", ordinary+group)["ok"])
        ok = run("autopilot", ordinary+partial)
        self.assertEqual((ok["ok"], ok["tests"], ok["skipped"]), (True,4,2))
        self.assertFalse(run("genes", b"")["ok"])
        self.assertFalse(run("genes", b"0 differential births passed\n")["ok"])
        self.assertTrue(run("genes", b"20 differential births passed, 1 twin\n")["ok"])
        archive = [ordinary,b"18/18 CPU archive comparisons passed",b"9 cooperative host comparisons passed",
                   b"Simulated rehearsal passed, 512 rows, two launches",b"Host checks passed for revision"]
        self.assertTrue(run("archive", b"\n".join(archive))["ok"])
        for i in range(len(archive)):
            self.assertFalse(run("archive", b"\n".join(archive[:i]+archive[i+1:]))["ok"])
        for name in ("archive.json","final/effects.cuh","genes_test.cpp","build.py"):
            self.assertIn("archive", engineering.select([engineering.CUDA+name])[0])
        self.assertEqual(engineering.select(["AGENTS.md","ROADMAP.md"]),(["assist","cpu"],[]))
        self.assertIn("pytest", engineering.SUITES["budget"][1])
        self.assertFalse(run("budget", b"2 skipped in 0.02s")["ok"])
        self.assertFalse(run("budget", b"1 passed, 1 deselected in 0.02s")["ok"])
        self.assertFalse(run("budget", b"2 passed, 1 skipped in 0.02s")["ok"])
        self.assertTrue(run("budget", b"2 passed in 1.06s")["ok"])
        with patch.object(engineering,"run_suite",return_value=ok):
            report = self.invoke("regress","--suite","autopilot","--brief","--logs",self.root/"logs")
        self.assertEqual(report["checks"][0]["skipped"],2)

    def test_publish_refuses_destination_change_during_validation(self):
        head = "b"*40
        initial = "original"
        target = initial
        def validate(**kwargs):
            nonlocal target
            target = "changed"
            return {"ok":True,"tree":"tree"}
        def fake_git(*args, **kwargs):
            if args[0] == "push":
                self.fail("attempted to publish to a different repository")
            return {("rev-parse","--show-toplevel"):str(engineering.ROOT),
                    ("rev-parse","HEAD"):head, ("rev-parse",head+"^{tree}"):"tree",
                    ("status","--porcelain"):"", ("rev-parse","--is-shallow-repository"):"false",
                    ("check-ref-format","refs/heads/candidate"):""}[args]
        with patch.object(engineering,"git",side_effect=fake_git), \
                patch.object(engineering,"destination",side_effect=lambda root:target), \
                patch.object(engineering,"remote_head",return_value="new"), \
                patch.object(engineering,"validate",side_effect=validate):
            result = self.invoke("release","publish","--branch","candidate","--expect","new",status=2)
            self.assertIn("origin changed", result["detail"])

    def test_followup_reports_only_counts_and_stale_state(self):
        from examples.research.duet.experience.duplication.delay.matched.balance import study
        from examples.research.duet.experience.duplication.delay.matched.readings import run
        from examples.research.duet.experience.duplication.delay.matched.switch import run as switch
        for tag,module,total in (("balance",study,3),("readings",run,28),("switch",switch,16)):
            path = self.root/tag
            path.mkdir()
            (path/".lock").touch()
            (path/"identity.json").write_text(json.dumps(module.identity()))
            report = self.invoke("tracks","--cpu",path)["tracks"]["cpu"][0]
            self.assertEqual(report["adapter"],tag)
            self.assertTrue(report["native"]["interrupted"])
            self.assertEqual(report["progress"]["total"],total)
            self.assertEqual(report["progress"]["main"],0)
            folder = path/"work-main"/"bad"
            folder.mkdir(parents=True)
            second = self.invoke("tracks","--cpu",path)["tracks"]["cpu"][0]
            self.assertEqual(second["availability"],"unavailable")

    def test_signal_monitor_counts_no_controls_and_hides_outcomes(self):
        from examples.research.duet.experience.duplication.delay.matched.signal import run
        identity = run.identity()
        (self.root/"identity.json").write_text(json.dumps(identity))
        folder = self.root/"work-intake-main"
        folder.mkdir()
        (folder/"source.sha256").write_text(identity["sources"]["intake-main"]+"\n")
        row = run.controls()["intake"][-1]
        case = folder/"-".join(map(str,run.study.key(row)))
        case.mkdir()
        data = run.table([row],run.a.HEADER)
        (case/(hashlib.sha256(data).hexdigest()+".csv")).write_bytes(data)
        cmd = ["tracks","--cpu",self.root]
        report = self.invoke(*cmd)["tracks"]["cpu"][0]
        self.assertEqual(report["adapter"],"signal")
        self.assertEqual(report["progress"]["total"],256)
        self.assertEqual(report["progress"]["main"],0)
        self.assertNotIn(str(row["seed"]),str(report))
        (folder/"source.sha256").write_text("mismatch")
        self.assertEqual(self.invoke(*cmd)["tracks"]["cpu"][0]["availability"],"unavailable")

    def test_forecast_counts_without_disclosing_outcomes_or_assuming_liveness(self):
        from examples.research.duet.experience.duplication.delay.matched.routes import forecast
        source = forecast.signal.DATA
        (self.root/"forecast-inputs.json").write_text(json.dumps(forecast.identity(source)))
        p = next(p for p in forecast.ordered(source) if p["active"])
        path = self.root/"work-main"/str(p["seed"])
        path.mkdir(parents=True)
        cmd = ["tracks","--cpu",self.root]
        def observe():
            return self.invoke(*cmd)["tracks"]["cpu"][0]
        (path/"out").write_bytes(b"partial")
        self.assertEqual(observe()["progress"]["main"],0)
        keys = forecast.run.a.HEADER
        raw = [str(p["seed"]), *(str(p[k]) for k in keys[keys.index("at2400"):keys.index("prefix_sha256")])]
        (path/"out").write_text(",".join(raw)+"\n")
        report = observe()
        self.assertEqual(report["progress"]["main"],1)
        self.assertEqual(report["progress"]["total"],33)
        self.assertIsNone(report["native"]["writer_lock"])
        self.assertNotIn(str(p["seed"]),str(report))
        (path/"out").write_bytes(b"bad\n")
        self.assertEqual(observe()["availability"],"unavailable")
