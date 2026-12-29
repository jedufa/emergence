"""CPU grants and review are exercised on the normal authenticated queue."""
import pytest

from . import cpu_science as cpu, panel, wire
from .coordinator import Coordinator
from .policy import Policy
from .test_pipeline import lab, entry, edit, post, read
from .test_gateway import NOW, REVISION, http, owner_policy


def configure(service):
    policy = service.policy.load()
    policy["science_cpu"] = dict(templates=list(cpu.ROUTES), principal="researcher",
        grant_id="cpu-test", revision=REVISION, expires_at=panel.utc(NOW+500),
        max_seconds=300, checkout=str(service.root))
    service.policy.path.write_bytes(wire.encode(policy))
    p = entry()["proposal"]
    return dict(grant_id="cpu-test", source_revision=REVISION, review_after=False, proposal=dict(
        template=cpu.LIFE, parameters={}, engine_sha256=cpu.identity(REVISION, cpu.LIFE),
        budget={"max_elapsed_seconds": 200}, **{k:p[k] for k in (
            "question", "hypothesis", "alternative", "prediction", "falsifier")}))


def test_cpu_scope_budget_engine_and_parameters(lab):
    service, client, other = lab
    item = configure(service)
    assert len(read(client)["cpu_templates"]) == 4
    assert not read(other)["cpu_templates"]
    assert other.call("edit_pipeline", body=edit(0, entries=[item]))[0] == 403
    for changes, expected in (({"engine_sha256":"a"*64},409), ({"budget":{"max_elapsed_seconds":400}},422)):
        proposed = dict(item, proposal=dict(item["proposal"], **changes))
        assert client.call("edit_pipeline", body=edit(0, entries=[proposed]))[0] == expected
    item["proposal"]["parameters"] = {"command":"unsupported"}
    with pytest.raises(wire.Error):
        client.call("edit_pipeline", body=edit(0, entries=[item]))
    assert read(client)["revision"] == 0


def test_independent_lane_and_negative_review(lab, monkeypatch):
    service, client, _ = lab
    item = dict(configure(service), independent=True, review_after=True)
    ids = post(client, 0, entries=[entry(), item, entry()])
    service.tick()
    service.tick()
    assert [r["id"] for r in read(client)["items"]] == [ids[1],ids[0],ids[2]]
    monkeypatch.setattr(cpu, "poll", lambda *args: dict(audit_state="verified_complete",
                        result={"verdict":"INSUFFICIENT_EXPOSURE"}))
    for _ in range(6):
        service.tick()
    view = read(client)
    assert view["pause_reason"] == "review_requested" and view["waiting"] == 1
    proof = client.call("get_pipeline_item", resource_id=ids[1])[1]["evidence"]
    assert proof["result"]["verdict"] == "INSUFFICIENT_EXPOSURE"
    assert not service.db.execute("SELECT item FROM pipeline_cpu WHERE finished IS NULL").fetchone()


def test_prespecified_threshold_skips_without_dispatch(lab):
    service, client, _ = lab
    parent, = post(client, 0, entries=[entry()])
    post(client, 1, entries=[dict(entry(), depends_on=parent, min_positive_pairs=999)])
    for _ in range(10):
        service.tick()
    assert read(client)["changes"][-1]["reason"] == "below_threshold"
    assert len(client.call("list_jobs")[1]["items"]) == 1


def test_review_only_releases_independent_work(lab, monkeypatch):
    service, client, _ = lab
    item = configure(service)
    first, blocked, separate = post(client, 0, entries=[
        dict(item, review_after=True), item, dict(item, independent=True)])
    service.tick()
    assert client.call("research_resume")[1]["pipeline"]["active_cpu_item_id"] == first
    monkeypatch.setattr(cpu, "poll", lambda *args: dict(audit_state="verified_complete", result={}))
    service.tick()
    view = read(client)
    assert view["pause_reason"] == "review_requested"
    assert view["active_cpu_item_id"] == separate
    assert view["items"][1]["id"] == blocked
    assert view["items"][1]["estimated_finish_at"] is None
    service.tick()
    assert read(client)["waiting"] == 1


def test_revoke_after_cpu_admission(lab):
    service, client, _ = lab
    item = configure(service)
    post(client, 0, entries=[item, item])
    service.tick()
    policy = service.policy.load()
    del policy["science_cpu"]
    service.policy.path.write_bytes(wire.encode(policy))
    service.tick()
    view = read(client)
    assert view["pause_reason"] == "invalid_grant"
    assert view["waiting"] == 1 and view["recent"][0]["state"] == "failed"


def test_followup_cannot_bypass_parent_review(lab):
    service, client, _ = lab
    item = configure(service)
    parent, = post(client, 0, entries=[dict(item, review_after=True)])
    child = dict(item, depends_on=parent, independent=True)
    status, _ = client.call("edit_pipeline", body=edit(1, entries=[child]))
    assert status == 422 and read(client)["waiting"] == 1


@pytest.mark.parametrize("expires, admitted", [(419, False), (420, True)])
def test_cpu_forecast_checks_full_cap_at_projected_start(lab, monkeypatch, expires, admitted):
    service, client, _ = lab
    item = configure(service)
    policy = service.policy.load()
    policy["science_cpu"]["expires_at"] = panel.utc(NOW + expires)
    service.policy.path.write_bytes(wire.encode(policy))
    now = NOW
    service.clock = lambda: now
    monkeypatch.setattr(cpu, "storage_ready", lambda: True)
    monkeypatch.setattr(cpu, "poll", lambda *args: dict(audit_state="verified_complete", result={}))
    first, second, third = post(client, 0, entries=[item, item, item])
    service.tick()
    now += 110
    service.tick()
    view = read(client)
    assert view["recent"][0]["id"] == first and view["active_cpu_item_id"] == second
    running, waiting = view["items"]
    assert running["estimated_finish_at"] == panel.utc(NOW + 220)
    # Measured work would fit in both cases. Admission requires all 200 seconds.
    assert waiting["estimate"]["seconds"] == 110
    assert waiting["holds"] == ([] if admitted else ["grant_expiring"])
    expected = panel.utc(NOW + 330) if admitted else None
    assert waiting["estimated_finish_at"] == view["estimated_finish_at"] == expected
    now += 110
    service.tick()
    view = read(client)
    assert view["active_cpu_item_id"] == (third if admitted else None)
    assert view["pause_reason"] == (None if admitted else "grant_expiring")
    assert view["waiting"] == (0 if admitted else 1)


def test_review_survives_three_day_gap_and_rechecks_cpu_grant(tmp_path, monkeypatch):
    cfg = tmp_path / "policy"
    rules = owner_policy(cfg)
    now = NOW
    days = 3 * 86400
    rules["principals"]["researcher"]["expires_at"] = panel.utc(NOW + days + 900)
    cfg.write_bytes(wire.encode(dict(rules, pipeline_enabled=True)))
    monkeypatch.setattr(cpu, "poll", lambda *args: dict(audit_state="verified_complete", result={}))

    def reopen():
        return Coordinator(tmp_path / "store", Policy(cfg), clock=lambda: now, revision=REVISION)

    with reopen() as service, http(service) as (client, _):
        item = configure(service)
        first, second = post(client, 0, entries=[dict(item, review_after=True), item])
        service.tick()
        now += 20
        service.tick()
        before = read(client)
        assert before["pause_reason"] == "review_requested"
    now += days
    with reopen() as service, http(service) as (client, _):
        assert not read(client)["worker_fresh"]
        service.tick()
        view = read(client)
        assert view["worker_fresh"] and view["revision"] == before["revision"]
        assert view["pause_reason"] == "review_requested"
        assert view["recent"][0]["id"] == first and view["items"][0]["id"] == second
        assert view["items"][0]["holds"] == ["invalid_grant"]
        assert view["estimated_finish_at"] is None
        post(client, view["revision"], "resume")
        service.tick()
        blocked = read(client)
        assert blocked["pause_reason"] == "invalid_grant" and blocked["waiting"] == 1
        assert service.db.execute("SELECT COUNT(*) FROM pipeline_cpu").fetchone()[0] == 1
