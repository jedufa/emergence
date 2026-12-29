"""Client workflow regressions, runnable without GPU, server or pytest."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from . import researcher as r, wire
from .client import Client

HASH = "a" * 64
REV = "b" * 40


def spec():
    return dict(founders=4, arms=["blank", "copy", "fresh"], control_arm="blank",
                question="Does inheritance affect survival?", hypothesis="Copy improves survival.",
                alternative="No improvement.", prediction="Positive paired contrast.",
                falsifier="Nonpositive effect.", prefix_ticks=20, challenge_ticks=10,
                budget=dict(max_gpu_seconds=30, max_elapsed_seconds=90, max_artifact_bytes=1000000))


def cap():
    return dict(template=r.NATIVE, engine_sha256=HASH, source_revision=REV, enabled=True,
                execution_kind="gpu", rehearsal_state="passed", analysis_ids=["duet.matched_survival.v1"])


class Gateway:
    base = "https://research.example.invalid"

    def __init__(self):
        self.calls = []
        self.preflights = []
        self.submissions = []
        self.lose = set()
        self.requests = {}
        self.plan = None
        self.job_state = "completed"
        self.plan_state = "ready"
        self.bad_summary = False
        self.command_pending = False
        self.command_rejected = False

    def call(self, operation, *, resource_id=None, query=None, body=None):
        self.calls.append(operation)
        if operation == "list_capabilities":
            return 200, dict(registry_revision="registry", templates=[cap()])
        if operation == "preflight_experiment":
            self.preflights.append(deepcopy(body))
            rid = body["request_id"]
            self.requests.setdefault(rid, dict(request_id=rid, command_id="command-preflight",
                                    plan_id=None, job_id=None, state="accepted"))
            self.plan = dict(id="plan-1", proposal=deepcopy(body["proposal"]), engine_sha256=HASH,
                             source_revision=REV, registry_revision="registry", state=self.plan_state,
                             holds=[], plan_sha256=HASH, native_plan_sha256=HASH,
                             expires_at="2030-01-01T00:00:00Z",
                             estimate=dict(assigned_rows=12, reserve_bytes=100))
            result = 202, self.requests[rid]
        elif operation == "get_command":
            assert resource_id == "command-preflight"
            return 200, dict(receipt=self.preflights[-1] and self.requests[self.preflights[-1]["request_id"]],
                             current_state="rejected" if self.command_rejected else "accepted" if self.command_pending else "applied", plan_id="plan-1",
                             error={"code": "unsupported_native_design", "message": "Unsupported native design."} if self.command_rejected else None)
        elif operation == "get_plan":
            assert resource_id == "plan-1"
            return 200, self.plan
        elif operation == "submit_experiment":
            self.submissions.append(deepcopy(body))
            rid = body["request_id"]
            self.requests.setdefault(rid, dict(request_id=rid, command_id="command-submit",
                                    plan_id="plan-1", job_id="job-1", state="applied"))
            result = 202, self.requests[rid]
        elif operation == "get_job":
            assert resource_id == "job-1"
            complete = self.job_state == "completed"
            p = dict(assigned_rows=12, committed_rows=12 if complete else 0,
                     in_flight_rows=0 if complete else 12, committed_batches=1 if complete else 0,
                     logical_world_ticks=120, physical_world_ticks=60, active_batch_seconds=2,
                     elapsed_seconds=15, attempted_gpu_seconds=15, charged_gpu_seconds=15,
                     failed_attempts=0, eta_seconds=None, eta_method=None)
            return 200, dict(id="job-1", state=self.job_state, audit_state="verified_complete" if complete else "not_started",
                             template_or_analysis=r.NATIVE, revision=2, plan_id="plan-1", plan_sha256=HASH,
                             source_revision=REV, engine_sha256=HASH, latest_snapshot_id="snapshot-1" if complete else None,
                             verified_receipt_sha256=HASH if complete else None, terminal_reason=None, holds=[],
                             progress=p, updated_at="2030-01-01T00:00:00Z")
        elif operation == "get_summary":
            assert query == {"snapshot_id": "snapshot-1"}
            return 200, dict(job_id="other" if self.bad_summary else "job-1", snapshot_id="snapshot-1",
                             plan_sha256=HASH, source_revision=REV, native_receipt_sha256=HASH,
                             audit_state="verified_complete", assigned_rows=12, committed_rows=12,
                             artifact_ids=[], limitations=["Reused cohort, exploratory."])
        else:
            raise AssertionError(operation)
        if operation in self.lose:
            self.lose.remove(operation)
            raise OSError("lost response")
        return result


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "continuation.json"
        self.g = Gateway()

    def tearDown(self):
        self.tmp.cleanup()

    def test_compact_design(self):
        p, _ = r.build_proposal(spec(), dict(templates=[cap()]))
        self.assertEqual(p["budget"]["max_logical_world_ticks"], 360)
        self.assertEqual([x["mode"] for x in p["parameters"]["arms"]], [0, 1, 2])
        self.assertEqual(p["design_role"], "exploratory")
        self.assertEqual(p["engine_sha256"], HASH)

    def test_invalid_budget_control_and_backend_fail(self):
        for changed in [dict(control_arm="missing"), dict(arms=["blank", "blank"]),
                        dict(budget={"max_logical_world_ticks": 1, **spec()["budget"]}),
                        dict(engine_sha256="b" * 64), dict(template="other")]:
            with self.subTest(changed=changed), self.assertRaises((ValueError, wire.Error)):
                r.build_proposal(dict(spec(), **changed), dict(templates=[cap()]))
        unavailable = dict(cap(), enabled=False)
        with self.assertRaises(ValueError):
            r.build_proposal(spec(), dict(templates=[unavailable]))

    def test_plan_only_then_explicit_submit(self):
        result = r.advance(self.g, self.path, spec=spec(), wait_seconds=0)
        self.assertEqual(result["phase"], "plan")
        self.assertFalse(self.g.submissions)
        result = r.advance(self.g, self.path, submit=True, grant="grant-1", wait_seconds=0)
        self.assertEqual(result["audit_state"], "verified_complete")
        self.assertEqual(result["summary"]["limitations"], ["Reused cohort, exploratory."])
        self.assertEqual(result["performance"]["physical_ticks_per_active_batch_second"], 30.0)
        self.assertEqual(result["performance"]["logical_ticks_per_active_batch_second"], 60.0)
        self.assertEqual(result["performance"]["physical_ticks_per_reported_elapsed_second"], 4.0)
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)
        self.assertEqual(len(self.g.submissions), 1)
        self.assertEqual(r.advance(self.g, self.path, wait_seconds=0)["job_id"], "job-1")
        self.assertEqual(len(self.g.submissions), 1)

    def test_lost_preflight_and_submit_replay_exact_id_body(self):
        self.g.lose.add("preflight_experiment")
        with self.assertRaises(OSError):
            r.advance(self.g, self.path, spec=spec(), submit=True, grant="grant-1", wait_seconds=0)
        self.g.lose.add("submit_experiment")
        with self.assertRaises(OSError):
            r.advance(self.g, self.path, submit=True, grant="grant-1", wait_seconds=0)
        self.assertEqual(self.g.preflights[0], self.g.preflights[1])
        out = r.advance(self.g, self.path, wait_seconds=0)
        self.assertEqual(self.g.submissions[0], self.g.submissions[1])
        self.assertEqual(out["job_id"], "job-1")
        self.assertEqual(len(self.g.requests), 2)

    def test_command_pending_returns_continuation_without_launch(self):
        self.g.command_pending = True
        out = r.advance(self.g, self.path, spec=spec(), submit=True, grant="grant-1", wait_seconds=0)
        self.assertEqual(out["command_state"], "accepted")
        self.assertFalse(self.g.submissions)
        self.g.command_pending = False
        # Explicit submit intent was saved before preflight; no second approval.
        self.assertEqual(r.advance(self.g, self.path, wait_seconds=0)["job_id"], "job-1")
        self.assertEqual(len(self.g.submissions), 1)

    def test_rejected_preflight_preserves_reason(self):
        self.g.command_rejected = True
        out = r.advance(self.g, self.path, spec=spec(), submit=True, grant="grant-1", wait_seconds=0)
        self.assertEqual(out["command_state"], "rejected")
        self.assertEqual(out["error"]["code"], "unsupported_native_design")
        self.assertFalse(self.g.submissions)

    def test_held_plan_and_changed_plan_do_not_launch(self):
        self.g.plan_state = "held"
        result = r.advance(self.g, self.path, spec=spec(), submit=True, grant="grant-1", wait_seconds=0)
        self.assertEqual(result["plan"]["state"], "held")
        self.g.plan["proposal"]["question"] = "Different question"
        with self.assertRaises(ValueError):
            r.advance(self.g, self.path, submit=True, grant="grant-1", wait_seconds=0)
        self.assertFalse(self.g.submissions)

    def test_wrong_origin_grant_and_summary_fail_closed(self):
        r.advance(self.g, self.path, spec=spec(), wait_seconds=0)
        self.g.base = "https://other.example.invalid"
        with self.assertRaises(ValueError):
            r.advance(self.g, self.path, submit=True, grant="grant-1", wait_seconds=0)
        self.g.base = Gateway.base
        self.g.bad_summary = True
        with self.assertRaises(ValueError):
            r.advance(self.g, self.path, submit=True, grant="grant-1", wait_seconds=0)
        with self.assertRaises(ValueError):
            r.advance(self.g, self.path, grant="grant-2", wait_seconds=0)
        self.assertEqual(len(self.g.submissions), 1)

    def test_running_and_local_recovery_are_not_claimed_complete(self):
        self.g.job_state = "running"
        out = r.advance(self.g, self.path, spec=spec(), submit=True, grant="grant-1", wait_seconds=0)
        self.assertIsNone(out["summary"])
        self.g.job_state = "interrupted"
        out = r.advance(self.g, self.path, wait_seconds=0)
        self.assertEqual(out["state"], "interrupted")
        self.assertIsNone(out["summary"])
        self.assertEqual(len(self.g.submissions), 1)

    def test_explicit_proxy_and_env_credential_configuration(self):
        config = Path(self.tmp.name) / "config.json"
        r.safe_write(config, {"origin": "https://research.example.invalid", "token_env": "ERG_TEST_TOKEN",
                              "use_environment_proxy": True})
        with patch.dict(os.environ, {"ERG_TEST_TOKEN": "fixture-secret"}):
            client = Client.from_config(config)
            self.assertEqual(client.base, Gateway.base)
            self.assertEqual(client.bearer, "fixture-secret")
        with self.assertRaises(ValueError):
            Client("http://127.0.0.1:8765", "test-token", use_environment_proxy=True)
        self.assertNotIn("fixture-secret", config.read_text())

    def test_bundle_is_explicit_source_only(self):
        output = Path(self.tmp.name) / "client.zip"
        r.bundle(output)
        with zipfile.ZipFile(output) as z:
            self.assertEqual(len(z.namelist()), 9)
            self.assertIsNone(z.testzip())
            self.assertIn("gateway/researcher.py", z.namelist())
            self.assertIn("remote_gateway.openapi.json", z.namelist())
            self.assertFalse(any("config" in name or "state" in name for name in z.namelist()))


if __name__ == "__main__":
    unittest.main()
