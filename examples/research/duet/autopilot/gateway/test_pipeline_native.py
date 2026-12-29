"""Offline acceptance on a checkout containing the commissioned ERG adapter.

Use the real native compiler and admission ledger. Never start the GPU scheduler.
"""
from importlib.util import find_spec

import pytest

from . import panel, wire
from .coordinator import Coordinator
from .policy import Policy
from .test_gateway import NOW, REVISION, http, owner_policy, proposal

pytestmark = pytest.mark.skipif(find_spec(f"{__package__}.native") is None,
                                reason="The native adapter is installed separately on the workstation.")


@pytest.fixture
def native_queue(tmp_path, monkeypatch):
    from . import native

    def unexpected(*args, **kwargs):
        pytest.fail("Offline admission must not launch or poll the native worker.")

    monkeypatch.setattr(native, "tick", unexpected)
    monkeypatch.setattr(native, "work", unexpected)
    config = tmp_path / "policy.json"
    policy = owner_policy(config)
    engine = native.engine()
    policy.update(pipeline_enabled=True, native_enabled=True,
                  fixtures_enabled=False, admission_enabled=False,
                  native_rehearsal=dict(status="SUCCESS", engine_sha256=engine))
    policy["native_grants"] = {"native": dict(
        principal="researcher", expires_at=panel.utc(NOW + 1000), templates=[panel.REAL],
        budgets=dict(max_gpu_seconds=1200, max_elapsed_seconds=1200, max_artifact_bytes=8 * 1024**3),
        native_limits=dict(max_attempts_per_job=1, max_attempts=2, max_queued_jobs=1,
                           max_concurrent_gpu_campaigns=1, owner_priority="always",
                           autonomous_followup=True, summary_export=True))}
    config.write_bytes(wire.encode(policy))
    p = proposal()
    p.update(template=panel.REAL, engine_sha256=engine)
    p["parameters"].update(prefix_ticks=57600, challenge_ticks=14400, max_batch_width=128)
    p["budget"].update(max_gpu_seconds=600, max_elapsed_seconds=600,
                       max_logical_world_ticks=576000, max_artifact_bytes=4 * 1024**3)
    entry = dict(grant_id="native", source_revision=REVISION, proposal=p, review_after=False)
    request = dict(request_id="native-queue-append-001", expected_revision=0, action="append",
                   entries=[entry], reason="Offline native admission test")

    def workstation():
        return Coordinator(tmp_path / "state", Policy(config), clock=lambda: NOW, revision=REVISION)

    return workstation, request, config, policy


def test_native_pipeline_uses_only_admitted_route_across_restart(native_queue):
    workstation, request, _, _ = native_queue
    first = request["entries"][0]
    request["entries"].append(dict(first, proposal=dict(first["proposal"], question="Second panel?")))
    with workstation() as service, http(service) as (client, other):
        status, receipt = client.call("edit_pipeline", body=request)
        assert status == 202
        assert other.call("edit_pipeline", body=request)[0] == 403
        assert service.db.execute("SELECT COUNT(*) FROM plans").fetchone()[0] == 0
        service.tick()
        state = client.call("get_pipeline")[1]
        assert [item["state"] for item in state["items"]] == ["queued", "waiting"]
        job_id = state["active_job_id"]
        job = client.call("get_job", resource_id=job_id)[1]
        assert job["template_or_analysis"] == panel.REAL
        assert job["engine_sha256"] == first["proposal"]["engine_sha256"]
        plan = client.call("get_plan", resource_id=job["plan_id"])[1]
        assert plan["proposal"] == first["proposal"]
        assert plan["estimate"]["assigned_rows"] == 8
        assert plan["plan_sha256"] == job["plan_sha256"]
    with workstation() as service, http(service) as (client, _):
        assert client.call("edit_pipeline", body=request) == (202, receipt)
        for _ in range(3):
            service.tick()  # The fixture scheduler must leave native work alone.
        assert client.call("get_pipeline")[1]["active_job_id"] == job_id
        assert client.call("get_job", resource_id=job_id)[1] == job
        assert service.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
        assert service.db.execute("SELECT COUNT(*) FROM native_attempts").fetchone()[0] == 0


def test_native_pipeline_checks_unattended_permission_twice(native_queue):
    workstation, request, config, policy = native_queue
    limits = policy["native_grants"]["native"]["native_limits"]
    with workstation() as service, http(service) as (client, _):
        limits["autonomous_followup"] = False
        config.write_bytes(wire.encode(policy))
        assert client.call("edit_pipeline", body=request)[0] == 403
        limits["autonomous_followup"] = True
        config.write_bytes(wire.encode(policy))
        assert client.call("edit_pipeline", body=request)[0] == 202
        limits["autonomous_followup"] = False
        config.write_bytes(wire.encode(policy))
        service.tick()
        state = client.call("get_pipeline")[1]
        assert state["pause_reason"] == "grant_template"
        assert state["active_job_id"] is None and state["waiting"] == 1
        assert service.db.execute("SELECT COUNT(*) FROM plans").fetchone()[0] == 0


def test_native_pipeline_cumulative_grant_failure_rolls_back(native_queue):
    workstation, request, config, policy = native_queue
    with workstation() as service, http(service) as (client, _):
        assert client.call("edit_pipeline", body=request)[0] == 202
        policy["native_grants"]["native"]["budgets"]["max_gpu_seconds"] = 599
        config.write_bytes(wire.encode(policy))
        service.tick()
        state = client.call("get_pipeline")[1]
        assert state["pause_reason"] == "grant_budget" and state["waiting"] == 1
        assert service.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0
        assert service.db.execute("SELECT COUNT(*) FROM plans").fetchone()[0] == 0
        assert service.db.execute("SELECT COUNT(*) FROM commands").fetchone()[0] == 0


def test_unsupported_design_rejected_before_it_can_wait_days(native_queue):
    workstation, request, _, _ = native_queue
    request["entries"][0]["proposal"]["parameters"]["prefix_ticks"] = 1
    with workstation() as service, http(service) as (client, _):
        assert client.call("edit_pipeline", body=request)[1]["code"] == "unsupported_native_design"
        assert not client.call("get_pipeline")[1]["items"]
