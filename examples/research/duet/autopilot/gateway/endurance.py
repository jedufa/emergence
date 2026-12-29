"""Elapsed-time queue/restart check. No network listener, real grants or GPU access."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import tempfile
import time

from . import panel, wire
from .coordinator import Coordinator
from .policy import Policy, authenticate


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def exercise(root, *, quick):
    # 48 * 360 commits with a ten-second cadence exceeds two days. Keep the
    # actual wall clock for deadlines, receipts and heartbeat measurements.
    count, width, cadence = (48, 360, 0.0) if quick else (48, 360, 10)
    cap = 7200
    key = secrets.token_hex(32)
    expiry = panel.utc(time.time() + 3 * 86400)
    revision = panel.source_revision()
    cfg = root / "policy.json"
    cfg.write_bytes(
        wire.encode(
            dict(
                pipeline_enabled=True,
                admission_enabled=True,
                fixtures_enabled=True,
                emergency_stop=False,
                principals={
                    "probe": dict(
                        scopes=["read", "submit", "control", "export"],
                        token_sha256=wire.sha(key.encode()),
                        expires_at=expiry,
                    )
                },
                grants={
                    "probe-only": dict(
                        principal="probe",
                        expires_at=expiry,
                        max_jobs=count,
                        budgets=dict(
                            max_gpu_seconds=10 * count,
                            max_cpu_seconds=10 * count,
                            max_elapsed_seconds=cap * count,
                            max_logical_world_ticks=width * 30 * count,
                            max_artifact_bytes=100000 * count,
                        ),
                    )
                },
            )
        )
    )
    cfg.chmod(0o600)

    def reopen():
        return Coordinator(root / "state", Policy(cfg), revision=revision)

    def call(service, path="/pipeline", body=None):
        cfg_now = service.policy.load()
        spec, target, query = wire.operation(
            "POST" if body else "GET", wire.MOUNT + path
        )
        status, response = service.request(
            authenticate(cfg_now, key, time.time()),
            cfg_now,
            spec,
            target,
            query,
            wire.encode(body) if body else b"",
        )
        require(status in (200, 202), "unexpected response")
        wire.validate(
            spec["responses"][str(status)]["content"]["application/json"]["schema"],
            response,
        )
        return response

    def entry(i):
        params = dict(
            founders=width // 2,
            fields_per_founder=1,
            control_arm="blank",
            prefix_ticks=20,
            challenge_ticks=10,
            max_batch_width=1,
            arms=[
                dict(arm_id="blank", mode=0, law=0, intervention=0),
                dict(arm_id="copy", mode=1, law=0, intervention=0),
            ],
        )
        proposal = dict(
            template=panel.FIXTURE,
            engine_sha256=panel.ENGINE,
            question=f"Can fixture {i} survive the elapsed queue test?",
            hypothesis="All rows conserved",
            alternative="An interrupted batch is lost",
            prediction="One receipt per unique assignment",
            falsifier="Any missing or duplicate assignment",
            design_role="exploratory",
            analysis_id=panel.SURVIVAL,
            parent_job_id=None,
            parent_snapshot_id=None,
            question_id=None,
            parameters=params,
            budget=dict(
                max_elapsed_seconds=cap,
                max_gpu_seconds=10,
                max_logical_world_ticks=width * 30,
                max_artifact_bytes=100000,
            ),
        )
        return dict(
            proposal=proposal,
            source_revision=revision,
            grant_id="probe-only",
            review_after=i == count - 1,
        )

    def identity(page):
        # Exclude changing forecasts and observed timestamps from continuity checks.
        return (
            page["revision"],
            page["pause_reason"],
            [
                (i["id"], i["job_id"], i["state"], i["committed_rows"])
                for i in page["items"]
            ],
        )

    start = time.monotonic()
    largest = 0
    ids, retries = [], []
    with reopen() as service:
        for i in range(0, count, 16):
            request = dict(
                action="append",
                expected_revision=call(service)["revision"],
                request_id=f"endurance-block-{i:04}",
                reason="Isolated fixture validation",
                entries=[entry(n) for n in range(i, min(i + 16, count))],
            )
            receipt = call(service, body=request)
            ids.extend(receipt["item_ids"])
            retries.append((request, receipt))
    require(len(set(ids)) == count, "duplicate admission")
    print(
        f"Source {revision}, {count} fixture panels with {width} rows each, {cadence}s cadence",
        flush=True,
    )
    total = 0
    previous = None
    checkpoint = None
    last = -1
    for limit in (width // 2, count * width // 2 + width // 2, count * width):
        with reopen() as service:
            if checkpoint:
                after = call(service)
                require(identity(after) == checkpoint, "changed queue after reopen")
                for request, receipt in retries:
                    require(call(service, body=request) == receipt, "receipt drift")
                print(
                    f"Reopened after {total} rows, original identities and receipts verified",
                    flush=True,
                )
            while total < limit:
                if previous is not None:
                    time.sleep(max(0, previous + cadence - time.monotonic()))
                current = time.monotonic()
                if previous:
                    largest = max(largest, current - previous)
                previous = current
                require(
                    current - start < (60 * 3600 if not quick else 90), "elapsed limit"
                )
                service.tick()
                states = service.db.execute(
                    'SELECT state,json_extract(payload,"$.progress.committed_rows") FROM jobs'
                ).fetchall()
                require(
                    all(s in ("queued", "running", "completed") for s, _ in states),
                    "unexpected job state",
                )
                updated = sum(n for _, n in states)
                if updated == total:
                    blocked = service.db.execute(
                        "SELECT pause_reason FROM pipeline_heads"
                    ).fetchone()[0]
                    require(blocked is None, "fixture admission held: " + str(blocked))
                require(total <= updated <= total + 1, "non-monotonic progress")
                total = updated
                if total != last and (total % width == 0 or total == 1):
                    last = total
                    size = (root / "state/gateway.sqlite").stat().st_size
                    print(
                        f"{time.monotonic() - start:.1f}s, {total} rows, {size} ledger bytes, max interval {largest:.3f}s",
                        flush=True,
                    )
            page = call(service)
            checkpoint = identity(page)
            if limit < count * width:
                require(
                    page["active_job_id"] and page["worker_fresh"], "missing active job"
                )
            else:
                require(
                    page["pause_reason"] == "review_requested" and not page["items"],
                    "review barrier",
                )
                jobs = set()
                audit = hashlib.sha256()
                for item in ids:
                    detail = call(service, "/pipeline/items/" + item)
                    job = detail["job_id"]
                    proof = call(service, "/jobs/" + job + "/summary")
                    require(
                        detail["state"] == "completed"
                        and proof["audit_state"] == "verified_complete"
                        and proof["committed_rows"] == proof["assigned_rows"] == width,
                        "incomplete receipt",
                    )
                    jobs.add(job)
                    audit.update(wire.encode([item, job, proof["snapshot_sha256"]]))
                require(len(jobs) == count and len(states) == count, "duplicate jobs")
                require(
                    service.db.execute("PRAGMA quick_check").fetchone()[0] == "ok",
                    "ledger integrity",
                )
    elapsed = time.monotonic() - start
    require(
        quick or (elapsed >= 48 * 3600 and largest < 15),
        "elapsed time or heartbeat gap",
    )
    return dict(
        source=revision,
        seconds=elapsed,
        panels=count,
        rows=total,
        max_interval_seconds=largest,
        reopens=2,
        quick=quick,
        receipts_sha256=audit.hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with args.report.open("x") as out:
        out.write(
            "# Isolated ERG fixture endurance\n\nStarted "
            + panel.utc(time.time())
            + "\n\n"
        )
        out.flush()
        try:
            with tempfile.TemporaryDirectory(prefix="erg-fixture-") as tmp:
                result = exercise(Path(tmp), quick=args.quick)
        except BaseException as exc:
            out.write("Incomplete. " + type(exc).__name__ + "\n")
            raise
        out.write(
            "Passed "
            + ("short rehearsal" if args.quick else "elapsed queue test")
            + ". Two ledger reopens, idempotent submissions and verified synthetic rows. "
            "No GPU workload or production traffic. Temporary ledger retired.\n\n"
            + json.dumps(result, sort_keys=True)
            + "\n"
        )
        print(result, flush=True)


if __name__ == "__main__":
    main()
