"""Remaining panel work in seconds. Neither an admission decision nor a deadline."""
import json
import math
from statistics import median

from .policy import deadline


def _shape(proposal):
    p = proposal["parameters"].copy()
    rows = p.pop("founders") * len(p["arms"])
    batches = math.ceil(rows / p["max_batch_width"])
    return (proposal["template"], proposal["engine_sha256"], p), rows, batches


def _history(db, owner, proposal):
    # Bound the scan even when no historical job qualifies. Do not mix
    # observations, analysis jobs or other principals' timings into a forecast.
    recent = db.execute("""
        SELECT j.payload, p.payload FROM (
            SELECT payload, plan_id, state FROM jobs WHERE owner=?
            ORDER BY seq DESC LIMIT 32
        ) j JOIN plans p ON p.id=j.plan_id
        WHERE p.owner=? AND j.state='completed'""", (owner, owner))
    shape, _, batches = _shape(proposal)
    direct, scaled = [], []
    for payload, plan in recent:
        job = json.loads(payload)
        if job["audit_state"] != "verified_complete":
            continue
        prior, rows, count = _shape(json.loads(plan)["proposal"])
        progress = job["progress"]
        seconds = progress["elapsed_seconds"]
        if (prior == shape and progress["assigned_rows"] == progress["committed_rows"] == rows
                and seconds and math.isfinite(seconds) and seconds > 0):
            # Startup, compilation and closeout are paid once per native job.
            # Prefer the same batch count, then extrapolate only measured batch work.
            work = progress.get("active_batch_seconds")
            if count == batches:
                direct.append(seconds)
            elif work and 0 < work <= seconds and progress.get("committed_batches") == count:
                scaled.append(seconds - work + work * batches / count)
            else:
                scaled.append(seconds * batches / count)
    yield from direct or scaled


def estimate(db, owner, proposal, job=None, *, now=None):
    """Prefer live measurements. The sample count covers comparable historical panels.

    Only the founder count may vary between comparable designs. When measured,
    startup overhead is kept separate. Large extrapolations are
    tentative. A projection above the elapsed cap is useful and stays visible.
    """
    cap = proposal["budget"]["max_elapsed_seconds"]
    result = dict(seconds=None, method="uncalibrated", samples=0, cap_seconds=cap)
    if job is not None:
        state = job["state"]
        if state == "completed":
            return dict(result, seconds=0, method="complete", cap_seconds=0)
        if state in {"failed", "cancelled", "quarantined"}:
            return dict(result, cap_seconds=0)
        progress = job["progress"]
        elapsed = progress["elapsed_seconds"] or 0
        remaining = cap - elapsed
        if now is not None and job.get("deadline_at"):
            remaining = min(remaining, deadline(job["deadline_at"]) - now)
        result["cap_seconds"] = max(0, math.ceil(remaining))
        if state not in {"running", "queued"}:
            return result
        if state == "running":
            eta = progress["eta_seconds"]
            if (progress["eta_method"] == "native_status" and eta is not None
                    and math.isfinite(eta) and eta >= 0):
                return dict(result, seconds=math.ceil(eta), method="native_status")
            done, total = progress["committed_rows"], progress["assigned_rows"]
            if done:
                if total and done < total and elapsed > 0:
                    seconds = math.ceil(elapsed * (total - done) / done)
                    return dict(result, seconds=seconds, method="progress")
                # All rows may be present while the worker is still auditing.
                return result
    durations = list(_history(db, owner, proposal))
    if durations:
        elapsed = (job["progress"]["elapsed_seconds"] or 0) if job and job["state"] == "running" else 0
        remaining = math.ceil(median(durations)-elapsed)
        if remaining > 0:
            result.update(seconds=remaining, method="history", samples=len(durations))
    return result
