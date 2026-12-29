"""Pipeline estimates use measured work, independently of admission limits."""
import pytest

from . import forecast, panel, wire
from .coordinator import Coordinator
from .test_gateway import NOW, REVISION, proposal


def test_live_progress_and_deadline():
    item = proposal()
    progress = dict(elapsed_seconds=10.4, assigned_rows=8, committed_rows=2,
                    in_flight_rows=4, eta_seconds=None, eta_method=None)
    job = dict(state="running", deadline_at=panel.utc(NOW + 14), progress=progress)
    assert forecast.estimate(None, "owner", item, job, now=NOW) == dict(
        seconds=32, cap_seconds=14, method="progress", samples=0)
    progress.update(eta_method="native_status", eta_seconds=2.2)
    assert forecast.estimate(None, "owner", item, job) == dict(
        seconds=3, cap_seconds=110, method="native_status", samples=0)
    progress.update(eta_seconds=None, committed_rows=8)
    assert forecast.estimate(None, "owner", item, job)["seconds"] is None
    progress.update(assigned_rows=None, elapsed_seconds=None)
    assert forecast.estimate(None, "owner", item, job, now=NOW) == dict(
        seconds=None, cap_seconds=14, method="uncalibrated", samples=0)
    job.update(state="completed")
    assert forecast.estimate(None, "owner", item, job) == dict(
        seconds=0, cap_seconds=0, method="complete", samples=0)


@pytest.mark.parametrize("state", ["held", "paused", "failed", "cancelled", "interrupted"])
def test_stale_worker_estimate(state):
    job = dict(state=state, deadline_at=panel.utc(NOW - 1),
               progress=dict(elapsed_seconds=5, eta_method="native_status", eta_seconds=4))
    assert forecast.estimate(None, "owner", proposal(), job, now=NOW) == dict(
        seconds=None, cap_seconds=0, method="uncalibrated", samples=0)


def test_history_is_local_bounded_and_matched(tmp_path):
    with Coordinator(tmp_path / "store", None, revision=REVISION) as service:
        db = service.db
        item = proposal()
        assert forecast.estimate(db, "owner", item) == dict(
            seconds=None, cap_seconds=120, method="uncalibrated", samples=0)

        def finish(seconds, owner="owner", audit="verified_complete", committed=8):
            seq = db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            plan, native, _ = panel.compile_fixture(item, 0, f"plan-{seq}", NOW, REVISION)
            db.execute("INSERT INTO plans VALUES(?,?,?,?,?)",
                       (plan["id"], owner, NOW + 600, wire.encode(plan), native))
            job = service.add_job(owner, "grant", plan, None, item["budget"], NOW)
            job.update(state="completed", audit_state=audit)
            job["progress"].update(elapsed_seconds=seconds, committed_rows=committed)
            service.save_job(dict(owner=owner, id=job["id"]), job, NOW + seconds)

        for duration in (10, 12, 100):
            finish(duration)
        finish(1, owner="other")
        finish(1, audit="reported_complete")
        finish(1, committed=1)
        finish(0)
        # 8 rows at width 3 become 16 rows, doubling the planned batch count.
        bigger = dict(item, parameters=dict(item["parameters"], founders=8))
        assert forecast.estimate(db, "owner", bigger) == dict(
            seconds=24, cap_seconds=120, method="history", samples=3)
        for change in (dict(template=panel.REAL), dict(engine_sha256="b" * 64),
                       dict(parameters=dict(item["parameters"], challenge_ticks=99))):
            assert forecast.estimate(db, "owner", dict(item, **change))["seconds"] is None
        for _ in range(32):
            finish(7)
        assert forecast.estimate(db, "owner", item) == dict(
            seconds=7, cap_seconds=120, method="history", samples=32)


def test_native_startup_cost_is_paid_once(tmp_path):
    with Coordinator(tmp_path / "store", None, clock=lambda: NOW, revision=REVISION) as service:
        item = proposal()
        plan, data, _ = panel.compile_fixture(item, 0, "plan-sample", NOW, REVISION)
        service.db.execute("INSERT INTO plans VALUES(?,?,?,?,?)",
                           (plan["id"], "owner", NOW + 600, wire.encode(plan), data))
        job = service.add_job("owner", "grant", plan, None, item["budget"], NOW)
        job.update(state="completed", audit_state="verified_complete")
        job["progress"].update(elapsed_seconds=23, active_batch_seconds=3,
                               committed_rows=8, committed_batches=3)
        service.save_job(dict(owner="owner", id=job["id"]), job, NOW+23)
        double = dict(item, parameters=dict(item["parameters"], founders=8))
        assert forecast.estimate(service.db, "owner", double)["seconds"] == 26
