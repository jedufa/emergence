"""Authenticated workstation queue, using only the deterministic fixture route."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Thread

import pytest

from . import panel, wire
from .client import Client
from .coordinator import Coordinator
from .policy import Policy
from .test_gateway import NOW, REVISION, http, owner_policy, proposal
from .transport import relay_dispatch, serve_on


def entry(question="First?", review=False):
    return dict(grant_id="owner-grant", source_revision=REVISION,
                proposal=dict(proposal(), question=question), review_after=review)


def edit(revision, action="append", **fields):
    return dict(request_id=f"pipeline-test-{revision:04d}-{action}", expected_revision=revision,
                action=action, reason="Review the next experiment", **fields)


def post(client, revision, action="append", **fields):
    code, response = client.call("edit_pipeline", body=edit(revision, action, **fields))
    assert code == 202, response
    return response["item_ids"]


def read(client, **query):
    status, page = client.call("get_pipeline", query=query)
    assert status == 200
    return page


@pytest.fixture
def lab(tmp_path):
    cfg = tmp_path / "policy.json"
    rules = owner_policy(cfg)
    rules["pipeline_enabled"] = True
    cfg.write_bytes(wire.encode(rules))
    service = Coordinator(tmp_path / "state", Policy(cfg), clock=lambda: NOW, revision=REVISION)
    with service, http(service) as (client, other):
        yield service, client, other


def test_atomic_edits_preserve_current_job_and_history(lab):
    service, client, other = lab
    assert not read(client)["items"]
    first, second, third = post(client, 0, entries=[entry(), entry("Second?"), entry("Third?")])
    assert read(other)["revision"] == 0
    assert other.call("get_pipeline_item", resource_id=first)[0] == 404
    service.tick()
    job = read(client)["active_job_id"]
    assert client.call("research_resume")[1]["pipeline"]["active_job_id"] == job
    assert client.call("edit_pipeline", body=edit(2, "remove", item_id=first))[0] == 409
    post(client, 2, "move", item_id=third, position=0)
    old, new = post(client, 3, "replace", item_id=third, entries=[entry("Revised?")])
    assert old == third
    assert [i["id"] for i in read(client)["items"]] == [first, new, second]
    assert client.call("get_pipeline_item", resource_id=third)[1]["state"] == "removed"
    assert client.call("get_pipeline_item", resource_id=new)[1]["entry"] == entry("Revised?")
    post(client, 4, "remove", item_id=second)
    post(client, 5, "pause")
    assert post(client, 6, "clear") == [new]
    assert read(client)["active_job_id"] == job
    for _ in range(6):
        service.tick()
    result = read(client, after_revision=6)
    assert result["items"] == [] and result["pause_reason"] == "researcher_pause"
    assert [change["action"] for change in result["changes"]] == ["clear", "finish"]
    assert client.call("get_summary", resource_id=job)[1]["audit_state"] == "verified_complete"
    assert client.call("list_jobs")[1]["items"][0]["id"] == job


def test_concurrent_lost_ack_and_stale_edits(lab):
    service, client, _ = lab
    body = edit(0, entries=[entry()])
    with ThreadPoolExecutor(max_workers=4) as threads:
        replies = list(threads.map(lambda _: client.call("edit_pipeline", body=body), range(4)))
    assert all(r == replies[0] for r in replies) and replies[0][0] == 202
    service.tick()
    assert client.call("edit_pipeline", body=body) == replies[0]
    assert client.call("edit_pipeline", body=dict(body, reason="Different"))[1]["code"] == "conflicting_replay"
    stale = client.call("edit_pipeline", body=edit(1, "clear"))
    assert stale[0] == 409 and stale[1]["current_revision"] == 2
    assert len(client.call("list_jobs")[1]["items"]) == 1


def test_late_freeze_offline_days_restart_and_review(tmp_path):
    path = tmp_path / "policy"
    rules = owner_policy(path)
    rules.update(pipeline_enabled=True)
    rules["principals"]["researcher"]["expires_at"] = panel.utc(NOW + 900000)
    grant = rules["grants"]["owner-grant"]
    grant.update(expires_at=panel.utc(NOW + 900000))
    grant["budgets"]["max_elapsed_seconds"] = 700000
    path.write_bytes(wire.encode(rules))
    now = NOW

    def start():
        return Coordinator(tmp_path / "store", Policy(path), clock=lambda: now, revision=REVISION)

    one = entry()
    one["proposal"]["budget"]["max_elapsed_seconds"] = 345600
    two = entry("Second?", True)
    two["proposal"]["budget"]["max_elapsed_seconds"] = 345600
    with start() as service:
        with http(service) as (client, _):
            ids = post(client, 0, entries=[one, two, entry("After review?")])
        # No client, relay or chat present. Only one grant and plan are consumed.
        for _ in range(3):
            service.tick()
        assert service.db.execute("SELECT COUNT(*) FROM plans").fetchone()[0] == 1
        now += 3 * 86400
    with start() as service:
        with http(service) as (client, _):
            page = read(client)
            assert not page["worker_fresh"] and page["items"][0]["committed_rows"] == 3
        for _ in range(3):
            service.tick()
        with http(service) as (client, _):
            page = read(client)
            assert page["items"][0]["id"] == ids[1] and page["items"][0]["state"] == "queued"
            assert page["items"][0]["estimate"]["seconds"] == 3 * 86400
            assert page["items"][0]["estimate"]["method"] == "history"
            assert page["items"][1]["estimated_finish_at"] is None
            assert service.db.execute("SELECT MAX(expires) FROM plans").fetchone()[0] == now + 600
        for _ in range(7):
            service.tick()
    with start() as service, http(service) as (client, _):
        page = read(client)
        assert page["pause_reason"] == "review_requested" and page["waiting"] == 1
        post(client, page["revision"], "resume")
        for _ in range(6):
            service.tick()
        assert read(client)["items"] == []
        assert len(client.call("list_jobs")[1]["items"]) == 3
        for i in ids:
            assert client.call("get_pipeline_item", resource_id=i)[1]["state"] == "completed"


def test_failed_dispatch_rolls_back_plan_budget_and_receipts(lab):
    service, client, _ = lab
    first, second = post(client, 0, entries=[entry(), entry()])
    path = service.policy.path
    cfg = service.policy.load()
    cfg["grants"]["owner-grant"]["budgets"]["max_gpu_seconds"] = 1
    path.write_bytes(wire.encode(cfg))
    service.tick()
    page = read(client)
    assert page["pause_reason"] == "grant_budget" and page["waiting"] == 2
    for table in ("commands", "plans", "jobs", "events"):
        assert not service.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    assert not service.db.execute("SELECT value FROM metadata WHERE key='fixture_counter'").fetchone()
    cfg["grants"]["owner-grant"]["budgets"]["max_gpu_seconds"] = 100
    path.write_bytes(wire.encode(cfg))
    post(client, page["revision"], "resume")
    service.tick()
    page = read(client)
    assert page["items"][0]["id"] == first and page["items"][1]["id"] == second
    assert len(client.call("list_jobs")[1]["items"]) == 1


@pytest.mark.parametrize("case", ["grant", "scope", "source", "stop", "integrity", "credentials"])
def test_worker_rechecks_authority_and_provenance(lab, case):
    service, client, _ = lab
    post(client, 0, entries=[entry()])
    cfg = service.policy.load()
    if case == "grant":
        cfg["grants"].clear()
    elif case == "scope":
        cfg["principals"]["researcher"]["scopes"].remove("submit")
    elif case == "source":
        service.revision = "b" * 40
    elif case == "stop":
        cfg["emergency_stop"] = True
    elif case == "credentials":
        cfg["principals"]["researcher"]["expires_at"] = panel.utc(NOW)
    else:
        with service.transaction():
            service.db.execute("UPDATE pipeline_items SET digest='damaged'")
    service.policy.path.write_bytes(wire.encode(cfg))
    service.tick()
    assert service.db.execute("SELECT pause_reason FROM pipeline_heads").fetchone()[0]
    assert not service.db.execute("SELECT count(*) FROM jobs").fetchone()[0]


def test_scope_and_invalid_edits_are_atomic(lab):
    service, client, _ = lab
    body = edit(0, entries=[entry(), dict(entry(), grant_id="foreign")])
    assert client.call("edit_pipeline", body=body)[0] == 403
    assert read(client)["revision"] == 0
    assert not service.db.execute("SELECT count(*) FROM pipeline_items").fetchone()[0]
    for invalid in [dict(body, action="clear"), dict(body, action="replace", item_id="test"),
                    dict(body, action="move"), dict(body, command="no"), dict(body, entries=[])]:
        with pytest.raises(wire.Error):
            client.call("edit_pipeline", body=invalid)
    cfg = service.policy.load()
    cfg["pipeline_enabled"] = False
    service.policy.path.write_bytes(wire.encode(cfg))
    assert client.call("edit_pipeline", body=body)[1]["code"] == "pipeline_disabled"
    assert not read(client)["enabled"]
    assert "pipeline" not in client.call("research_resume")[1]
    cfg.update(pipeline_enabled=True)
    cfg["principals"]["researcher"]["scopes"].remove("submit")
    service.policy.path.write_bytes(wire.encode(cfg))
    assert client.call("edit_pipeline", body=body)[0] == 403


def test_job_control_is_separate_and_cancel_blocks_next(lab):
    service, client, _ = lab
    post(client, 0, entries=[entry(), entry()])
    for _ in range(3):
        service.tick()
    jid = read(client)["active_job_id"]
    for action in ("pause", "cancel"):
        job = client.call("get_job", resource_id=jid)[1]
        assert client.call("control_job", resource_id=jid, body=dict(
            request_id=f"pipeline-control-{action}", expected_revision=job["revision"],
            action=action, reason="fixture test"))[0] == 202
        service.tick()
        if action == "pause":
            assert read(client)["active_job_id"] == jid
    assert read(client)["pause_reason"] == "cancelled"
    assert len(client.call("list_jobs")[1]["items"]) == 1


@pytest.mark.parametrize("defect", ["reported_complete", "damaged", "malformed", "wrong_receipt", "wrong_plan"])
def test_only_verified_complete_advances(lab, monkeypatch, defect):
    service, client, _ = lab
    first, _ = post(client, 0, entries=[entry(), entry()])
    real_publish = service.publish

    def alter(*args, **kwargs):
        real_publish(*args, **kwargs)
        if kwargs["complete"]:
            if defect == "malformed":
                service.db.execute("UPDATE snapshots SET payload='{}'")
            elif defect == "wrong_plan":
                service.db.execute("UPDATE plans SET native=x'01'")
            elif defect == "damaged":
                service.db.execute("UPDATE snapshots SET payload=?", (wire.encode({"snapshot_sha256": "bad"}),))
            else:
                job = args[1]
                if defect == "reported_complete":
                    job["audit_state"] = defect
                else:
                    job["verified_receipt_sha256"] = "0" * 64
                service.db.execute("UPDATE jobs SET payload=?", (wire.encode(job),))

    monkeypatch.setattr(service, "publish", alter)
    for _ in range(7):
        service.tick()
    assert read(client)["pause_reason"] in {"unverified", "snapshot_integrity", "pipeline_integrity"}
    assert client.call("get_pipeline_item", resource_id=first)[1]["state"] == "unverified"
    assert len(client.call("list_jobs")[1]["items"]) == 1


@contextmanager
def relay(policy, key, origin):
    with serve_on(("127.0.0.1", 0), relay_dispatch(policy, key, origin)) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield Client(f"http://127.0.0.1:{server.server_port}", "researcher")
        finally:
            server.shutdown()
            thread.join()


def test_relay_loss_and_reconnect(tmp_path, monkeypatch):
    cfg = tmp_path / "policy"
    cfg.write_bytes(wire.encode(dict(owner_policy(cfg), pipeline_enabled=True)))
    monkeypatch.setattr("time.time", lambda: NOW)
    key = bytes(range(32))
    policy = Policy(cfg, relay=True)
    with Coordinator(tmp_path / "state", Policy(cfg), clock=lambda: NOW, revision=REVISION) as service:
        with http(service, key) as (host, _):
            with relay(policy, key, host.base) as client:
                item, = post(client, 0, entries=[entry()])
            for _ in range(5):
                service.tick()
            with relay(policy, key, host.base) as new_client:
                assert read(new_client)["items"] == []
                result = new_client.call("get_pipeline_item", resource_id=item)[1]
                assert result["state"] == "completed" and result["job_id"]


def test_recent_delta_pages_and_live_time_estimates(lab):
    service, client, _ = lab
    clock = [NOW]
    service.clock = lambda: clock[0]
    post(client, 0, entries=[entry(), entry()])
    for _ in range(3):
        service.tick()
        clock[0] += 3
    live = read(client)["items"][0]
    assert live["estimate"]["method"] == "progress"
    assert live["estimated_finish_at"] == panel.utc(clock[0] + 10)
    for _ in range(2):
        service.tick()
        clock[0] += 3
    queued, = read(client)["items"]
    assert queued["estimate"] == dict(method="history", samples=1, seconds=12, cap_seconds=120)
    assert queued["estimated_finish_at"] == panel.utc(clock[0] + 12)
    for rev in range(3, 13):
        post(client, rev, "pause" if rev % 2 else "resume")
    page = read(client, after_revision=0)
    assert page["more_changes"] and [c["revision"] for c in page["changes"]] == list(range(1, 11))
    tail = read(client, after_revision=10)
    assert not tail["more_changes"] and [c["revision"] for c in tail["changes"]] == [11, 12, 13]
    assert read(client, after_revision=13)["changes"] == []


def test_overflow_replay_revocation_and_exact_position(lab):
    service, client, _ = lab
    group = [entry()] * 16
    for rev in range(4):
        post(client, rev, entries=group)
    assert client.call("edit_pipeline", body=edit(4, entries=[entry()]))[1]["code"] == "pipeline_full"
    last = read(client)["items"][-1]
    post(client, 4, "move", item_id=last["id"], position=1)
    page = read(client)
    assert page["changes"][-1]["position"] == 1 and page["items"][1] == last
    cfg = service.policy.load()
    cfg["grants"].clear()
    service.policy.path.write_bytes(wire.encode(cfg))
    assert client.call("edit_pipeline", body=edit(0, entries=group))[0] == 403
    assert len(post(client, 5, "clear")) == 64


def test_real_template_never_becomes_a_fixture(lab):
    _, client, _ = lab
    item = entry()
    item["proposal"].update(template=panel.REAL)
    status, _ = client.call("edit_pipeline", body=edit(0, entries=[item]))
    assert status in {403, 422} and read(client)["waiting"] == 0
