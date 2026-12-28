"""A stopped owner campaign remains addressable, with evidence gated by report hash."""
from copy import deepcopy
import base64

from . import history, panel, wire
from .coordinator import Coordinator
from .policy import Policy
from .test_gateway import NOW, REVISION, http, owner_policy


def test_native_history_survives_exit_restart_and_later_report(tmp_path):
    cfg = tmp_path / "policy.json"
    policy = owner_policy(cfg)
    policy["monitor_owner"] = "researcher"
    for credential in policy["principals"].values():
        credential["expires_at"] = panel.utc(NOW + 172800)
    cfg.write_bytes(wire.encode(policy))
    identifier = "campaign-opaque"
    root = tmp_path / "state"
    now = NOW
    observation = dict(id=identifier, state="running", observed_at=panel.utc(now),
                       progress=dict(total=8, completed=4, batches=1, in_flight=4,
                                     logical_world_ticks=20, physical_world_ticks=8,
                                     batch_seconds=1, remaining_seconds=1.6))
    monitoring = dict(campaigns=[observation], available=True, devices=[], processes=[],
                      process_query_complete=True, processes_truncated=False)
    with Coordinator(root, Policy(cfg), clock=lambda: now, revision=REVISION) as service:
        service.reconcile_monitor(policy, monitoring, {}, [])
        service.tick()  # The fixture scheduler must ignore owner-native jobs.
        row = service.row("jobs", "researcher", identifier)
        assert row["state"] == "running"
        with http(service) as (client, _):
            status, state = client.call("get_job", resource_id=identifier)
            assert status == 200 and state["progress"]["eta_seconds"] == 2
            state["progress"]["eta_seconds"] = 1.6  # Prior release's persisted form.
            service.db.execute("UPDATE jobs SET payload=? WHERE id=?", (wire.encode(state), identifier))
            service.db.commit()
            assert client.call("get_job", resource_id=identifier)[1]["progress"]["eta_seconds"] == 2
            assert client.call("list_jobs")[1]["items"][0]["progress"]["eta_seconds"] == 2
        second = deepcopy(monitoring)
        second["campaigns"][0]["process_id"] = "replacement-process"
        service.reconcile_monitor(policy, second, {}, [])
        assert service.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1

    now += 45
    with Coordinator(root, Policy(cfg), clock=lambda: now, revision=REVISION) as service:
        service.reconcile_monitor(policy, dict(monitoring, campaigns=[]), {}, [])
        assert service.row("jobs", "researcher", identifier)["state"] == "unknown"
        report = history.Report(identifier, "a" * 64, "b" * 64, REVISION, panel.utc(now),
                                {"assigned_rows":8,"committed_rows":8,"committed_batches":2},
                                dict(contrast_label="matched", independent_founders=2, units=2,
                                     unit="independent_founder", fields_per_unit=2, arm_parameters=[[0,0,0],[1,0,0]],
                                     assigned_per_arm=4, survivors_by_arm=[2,3], weights=[-1,1],
                                     mean_paired_effect=.25, uncertainty=None, early_extinctions=None,
                                     exclusions=None, positive=1, negative=0, ties=1))
        service.reconcile_monitor(policy, None, {}, [report])
        with http(service) as (client, other):
            status, state = client.call("get_job", resource_id=identifier)
            assert status == 200 and state["state"] == "completed"
            assert state["audit_state"] == "reported_complete"
            assert client.call("get_summary", resource_id=identifier)[0] == 404
            assert other.call("get_job", resource_id=identifier)[0] == 404
            policy["approved_report_sha256"] = [report.digest]
            cfg.write_bytes(wire.encode(policy))
            service.reconcile_monitor(policy, dict(monitoring, campaigns=[]), {}, [report])
            status, summary = client.call("get_summary", resource_id=identifier)
            assert status == 200 and summary["retained_contrast"]["mean_paired_effect"] == .25
            assert summary["early_extinctions"] is None
            status, resume = client.call("research_resume")
            assert status == 200 and not resume["native_admission_enabled"]
            assert resume["recent_jobs"][0]["current_summary"]["snapshot_id"] == summary["snapshot_id"]
            status, artifacts = client.call("list_artifacts", resource_id=identifier,
                                            query={"snapshot_id": summary["snapshot_id"]})
            assert status == 200
            artifact = artifacts["items"][0]
            aid = artifact["id"]
            original = artifact["sha256"]
            now += 86401
            service.tick()
            assert client.call("get_artifact", resource_id=aid)[0] == 410
            renewal = dict(request_id="renew-native-summary", artifact_sha256=original)
            status, first = client.call("renew_summary_artifact", resource_id=aid, body=renewal)
            assert status == 202
            assert client.call("renew_summary_artifact", resource_id=aid, body=renewal) == (202, first)
            status, chunk = client.call("read_artifact_chunk", resource_id=aid, query=dict(offset=0, length=65536))
            assert status == 200
            data = base64.b64decode(chunk["data_base64"])
            assert wire.sha(data) == original and len(data) == artifact["size_bytes"]
            service.reconcile_monitor(policy, dict(monitoring, campaigns=[]), {}, [report])
            assert client.call("get_summary", resource_id=identifier)[1] == summary
            status, error = client.call("control_job", resource_id=identifier, body=dict(
                request_id="native-control-test", action="pause", reason="test", expected_revision=state["revision"]
            ))
            assert status == 409 and error["code"] == "read_only_job"
            policy["approved_report_sha256"] = []
            cfg.write_bytes(wire.encode(policy))
            assert client.call("get_summary", resource_id=identifier)[0] == 404


def test_replacement_credential_preserves_scope_and_expires_independently(tmp_path):
    cfg = tmp_path / "policy.json"
    policy = owner_policy(cfg)
    replacement = "replacement-test-key"
    policy["principals"]["researcher"]["replacement"] = {
        "token_sha256": wire.sha(replacement.encode()), "expires_at": panel.utc(NOW + 100)
    }
    cfg.write_bytes(wire.encode(policy))
    with Coordinator(tmp_path / "state", Policy(cfg), clock=lambda: NOW, revision=REVISION) as service:
        from .policy import authenticate, authorized_principal
        from pytest import raises

        loaded = service.policy.load()
        owner = authorized_principal(loaded, "researcher", NOW)
        assert authenticate(loaded, replacement, NOW + 99) == owner
        assert authenticate(loaded, "researcher", NOW + 101) == owner
        with raises(wire.Error, match="A current research credential is required"):
            authenticate(loaded, replacement, NOW + 101)


def test_terminal_status_after_process_exit_is_bounded_to_known_manifest(tmp_path):
    from . import monitor

    root = tmp_path / "approved"
    folder = root / "run"
    folder.mkdir(parents=True)
    file = folder / "status.json"
    cfg = tmp_path / "policy.json"
    policy = owner_policy(cfg)
    policy.update(monitor_owner="researcher", monitor_roots=[str(root)])
    cfg.write_bytes(wire.encode(policy))
    identity = "c" * 64
    status = dict(state="running", manifest=identity, updated=NOW, completed=4, total=8)
    file.write_bytes(wire.encode(status))
    row, data = monitor.native_status(folder, "old-process")
    identifier = row["id"]
    monitoring = dict(campaigns=[row], available=True, devices=[], processes=[],
                      process_query_complete=True, processes_truncated=False)
    state = tmp_path / "state"
    with Coordinator(state, Policy(cfg), clock=lambda: NOW, revision=REVISION) as service:
        service.reconcile_monitor(policy, monitoring, {identifier: data}, [])
        assert service.row("jobs", "researcher", identifier)["state"] == "running"
    empty = dict(monitoring, campaigns=[])
    with Coordinator(state, Policy(cfg), clock=lambda: NOW + 45, revision=REVISION) as service:
        known = service.known_campaigns("researcher")
        file.write_bytes(wire.encode(dict(status, state="failed", manifest="d" * 64)))
        assert list(monitor.stopped_statuses(policy, known, set())) == []
        file.write_bytes(wire.encode(dict(status, state="interrupted")))
        stopped = list(monitor.stopped_statuses(policy, known, set()))
        assert len(stopped) == 1
        service.reconcile_monitor(policy, empty, {}, [], stopped)
        assert service.row("jobs", "researcher", identifier)["state"] == "interrupted"
        assert list(monitor.stopped_statuses(dict(policy, monitor_roots=[]), known, set())) == []
        file.write_bytes(wire.encode(dict(status, state="failed")))
        stopped = list(monitor.stopped_statuses(policy, known, set()))
        service.reconcile_monitor(policy, empty, {}, [], stopped)
        assert service.row("jobs", "researcher", identifier)["state"] == "failed"
