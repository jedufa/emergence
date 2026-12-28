"""Grant decisions share the native scheduler's durable ledger and limits."""
from copy import deepcopy

import pytest

from . import grants, native, panel, wire
from .coordinator import Coordinator
from .policy import Policy
from .test_gateway import NOW, REVISION, http, owner_policy


def request_body(request_id="grant-request-0001", gpu_seconds=300):
    return dict(request_id=request_id, purpose="Matched Duet commissioning panel",
                expires_at=panel.utc(NOW + 400),
                budgets=dict(max_gpu_seconds=gpu_seconds, max_elapsed_seconds=600,
                             max_artifact_bytes=4 * 1024**3),
                limits=dict(max_attempts_per_job=1, max_attempts=2, max_queued_jobs=1,
                            autonomous_followup=False, summary_export=True))


def test_api_request_waits_for_owner_and_preserves_audited_decision(tmp_path):
    cfg = tmp_path / "policy.json"
    owner_policy(cfg)
    root = tmp_path / "state"
    body = request_body()
    with Coordinator(root, Policy(cfg), clock=lambda: NOW, revision=REVISION) as service, http(service) as (client, other):
        status, pending = client.call("request_grant", body=body)
        assert status == 202 and pending["status"] == "pending" and pending["grant_id"] is None
        identifier = pending["id"]
        assert client.call("request_grant", body=body) == (202, pending)
        assert client.call("request_grant", body=dict(body, purpose="Changed"))[0] == 409
        assert other.call("get_grant_request", resource_id=identifier)[0] == 404

        approved = grants.manage(root, cfg, "approve", identifier, NOW)
        assert approved["grant_id"] == identifier and approved["approval"] == "manual"
        assert client.call("get_grant_request", resource_id=identifier) == (200, approved)
        resume = client.call("research_resume")[1]
        assert resume["native_grants"][0]["remaining_gpu_seconds"] == 300
        assert client.call("request_grant", body=body) == (202, approved)

        revoked = grants.manage(root, cfg, "revoke", identifier, NOW)
        assert revoked["grant_id"] is None and revoked["status"] == "revoked"
        assert client.call("get_grant_request", resource_id=identifier) == (200, revoked)
        assert client.call("research_resume")[1]["native_grants"] == []
    with Coordinator(root, Policy(cfg), clock=lambda: NOW, revision=REVISION) as service, http(service) as (client, _):
        assert client.call("request_grant", body=body) == (202, revoked)


def test_auto_approval_shares_owner_pool_and_never_resets_usage(tmp_path):
    cfg = tmp_path / "policy.json"
    policy = owner_policy(cfg)
    policy["native_enabled"] = True
    policy["native_rehearsal"] = dict(status="SUCCESS", engine_sha256=native.engine())
    pool = grants.grant_rule("researcher", request_body(gpu_seconds=400))
    pool["native_limits"]["max_queued_jobs"] = 4
    policy["native_grants"] = {"pool": pool}
    cfg.write_bytes(wire.encode(policy))
    root = tmp_path / "state"
    with Coordinator(root, Policy(cfg), clock=lambda: NOW, revision=REVISION) as service, http(service) as (client, other):
        grants.manage(root, cfg, "auto-on", "pool", NOW)
        first = client.call("request_grant", body=request_body())[1]
        second = client.call("request_grant", body=request_body("grant-request-0002"))[1]
        assert first["approval"] == second["approval"] == "automatic"
        assert first["pool_id"] == second["pool_id"] == "pool"
        assert other.call("request_grant", body=request_body())[1]["status"] == "pending"
        assert client.call("request_grant", body=request_body("grant-request-0003", 401))[1]["status"] == "pending"

        with service.transaction():
            service.db.execute("INSERT INTO native_attempts VALUES(?,?,?,?,?,?,?,?,?,?)",
                               ("attempt-1", first["id"], "actual-job", NOW, 300, 600, 250, 100, "settled", 0))
        grants.manage(root, cfg, "revoke", first["id"], NOW)
        with service.transaction():
            effective = grants.active_policy(service.db, policy, NOW)
            assert native.grant_remaining(service.db, effective, second["id"])["max_gpu_seconds"] == 150
            assert native.grant_remaining(service.db, effective, "pool")["attempts"] == 1
            with pytest.raises(wire.Error, match="cumulative grant budget"):
                native.reserve(service, "researcher", effective, second["id"],
                               request_body()["budgets"], NOW)
        exhausted = client.call("request_grant", body=request_body("grant-request-0005"))[1]
        assert exhausted["status"] == "pending" and exhausted["grant_id"] is None
        grants.manage(root, cfg, "auto-off", "researcher", NOW)
        assert client.call("request_grant", body=request_body("grant-request-0004"))[1]["status"] == "pending"
        assert client.call("get_grant_request", resource_id=second["id"])[1]["status"] == "approved"

        policy = deepcopy(policy)
        del policy["native_grants"]["pool"]
        cfg.write_bytes(wire.encode(policy))
        assert client.call("get_grant_request", resource_id=second["id"])[1]["status"] == "revoked"
        assert client.call("request_grant", body=request_body("grant-request-0002"))[1]["status"] == "revoked"
