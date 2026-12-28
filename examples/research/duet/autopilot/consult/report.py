"""Read-only operator snapshot. Never export provider payloads or free-form event detail."""
from collections import Counter
import json
import re
import time

from .ledger import get


def _numbers(body):
    return {k: v for k, v in body.items() if type(v) in (int, float)}


def _event(row):
    # Event IDs, kinds and reason codes are manager-owned. Do not copy exception
    # text, provider configuration, thread identifiers or paths into the feed.
    detail = json.loads(row["detail"])
    out = {k: row[k] for k in ("seq", "at", "kind")}
    if re.fullmatch(r"[a-zA-Z0-9_-]{1,180}", row["ref"] or ""):
        out["ref"] = row["ref"]
    for key in ("code", "reason", "state"):
        value = detail.get(key)
        if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,40}", value):
            out[key] = value
    return out


def _claim(row):
    body = json.loads(row["body"])
    counts = _numbers(body["counts"])
    informative = sum(bool(o["losses"] or o["contradictions"]) for o in body.get("origins", []))
    return dict(run=row["run"], at=row["at"], verdict=row["verdict"], target=body["target"],
                fresh=body["fresh"], source=body["source"], counts=counts, exclusions=_numbers(body["exclusions"]),
                informative_origins=informative, single_origin=informative == 1,
                needs_targeted_protocol=body["needs_targeted_protocol"])


def _consultations(db, since, now):
    # Include failed attempts and evidence re-requests. Each request contributes
    # at most one raw baseline, even if its dossier was sent repeatedly.
    counts = Counter()
    seconds = 0
    tokens = dict(input_tokens=0, output_tokens=0)
    missing = Counter()
    sizes = Counter()
    raw = {}
    for row in db.execute("""
        SELECT a.request, a.state, a.started, a.finished, a.usage,
               length(CAST(a.sent AS BLOB)) AS bytes, r.body
        FROM attempts a JOIN requests r ON r.id=a.request
        WHERE a.started >= ?""", (since,)):
        counts[row["state"]] += 1
        seconds += max(0, (row["finished"] or now) - row["started"])
        usage = json.loads(row["usage"] or "{}") or {}
        for key in tokens:
            value = usage.get(key)
            if type(value) is int and value >= 0:
                tokens[key] += value
            else:
                missing[key] += 1
        key = row["request"]
        if row["bytes"]:
            sizes[key] += row["bytes"]
            n = json.loads(row["body"]).get("raw_bytes")
            if type(n) is int and n > 0:
                raw[key] = n

    comparison = dict(
        paired_requests=len(raw), dossier_bytes=sum(sizes[k] for k in raw) if raw else None,
        raw_bytes=sum(raw.values()) if raw else None,
        scope="Stored request JSON including retries versus one raw input per paired request. "
              "Bytes do not measure model token savings or scientific benefit.",
    )
    return dict(attempts=sum(counts.values()), states=dict(counts), seconds=round(seconds, 3),
                known_tokens=tokens, unknown_attempts=dict(missing), dossier_bytes=sum(sizes.values()),
                **{k: None if missing[k] else n for k, n in tokens.items()}), comparison


def status(db, after=0, days=7):
    """Report a bounded cursor page and the last N days, with Unix timestamps."""
    if type(days) is not int or days < 1 or type(after) is not int or after < 0:
        raise ValueError("invalid interval or event cursor")
    now = time.time()
    since = now - days * 86400
    events = [_event(r) for r in db.execute(
        "SELECT * FROM events WHERE seq>? ORDER BY seq LIMIT 101", (after,))]
    runs = dict(db.execute("SELECT state,count(*) FROM runs GROUP BY state"))
    requests = dict(db.execute("SELECT state,count(*) FROM requests GROUP BY state"))
    queued = db.execute("""
        SELECT r.id,q.body FROM requests r JOIN questions q ON q.id=r.question
        WHERE r.state='queued' ORDER BY r.generation>0 DESC,q.priority,r.rowid LIMIT 1""").fetchone()
    pending = None
    if queued:
        body = json.loads(queued["body"])
        pending = dict(request=queued["id"], question=body["question"], reason=body["reason"])
    active = []
    for row in db.execute("""
        SELECT a.id, a.provider, a.started, r.id AS request, r.deadline, q.body
        FROM attempts a JOIN requests r ON r.id=a.request JOIN questions q ON q.id=r.question
        WHERE a.state='running' ORDER BY a.started"""):
        q = json.loads(row["body"])
        provider = row["provider"] if row["provider"] in ("bridge", "codex", "local", "agy") else "unknown"
        active.append(dict(attempt=row["id"], provider=provider, request=row["request"],
                           started=row["started"], deadline=row["deadline"],
                           question=q["question"], reason=q["reason"]))
    next_run = db.execute("""
        SELECT r.id FROM runs r LEFT JOIN runs parent ON parent.id=r.source
        WHERE r.state='ready' AND (r.source IS NULL OR parent.state='audited')
        ORDER BY r.rowid LIMIT 1""").fetchone()
    failure_rows = db.execute("""
        SELECT id,state FROM runs WHERE state IN ('blocked','quarantined')
        ORDER BY rowid DESC LIMIT 10""")
    failures = [dict(r) for r in failure_rows]
    failures.extend(dict(r) for r in db.execute("""
        SELECT id,state FROM requests WHERE state IN ('failed','rejected')
        ORDER BY rowid DESC LIMIT 10"""))
    evidence = []
    for r in db.execute("SELECT * FROM evidence ORDER BY rowid DESC LIMIT 8"):
        body = json.loads(r["body"])
        evidence.append(dict(run=r["run"], sha=r["sha"], summary=_numbers(body["summary"]),
                             questions=len(body["questions"])))
    latest = [_claim(r) for r in db.execute("SELECT * FROM claims ORDER BY at DESC LIMIT 8")]
    weekly = [_claim(r) for r in db.execute("SELECT * FROM claims WHERE at>=?", (since,))]
    verdicts = dict(Counter(c["verdict"] for c in weekly))
    single_origin = [c["run"] for c in weekly if c["single_origin"]]
    activity = dict(db.execute("SELECT kind,count(*) FROM events WHERE at>=? GROUP BY kind", (since,)))
    audits = activity.get("audit", 0)
    last = db.execute("SELECT ref FROM events WHERE kind='audit' ORDER BY seq DESC LIMIT 1").fetchone()
    worker_seconds = db.execute("""
        SELECT sum(max(0, min(coalesce(finished, ?), ?) - max(started, ?)) * workers)
        FROM spend WHERE coalesce(finished, ?) >= ?""", (now, now, since, now, since)).fetchone()[0]
    consultations, comparison = _consultations(db, since, now)
    reserved = db.execute(
        "SELECT sum(ticks_bound) FROM runs WHERE state IN ('ready','running')").fetchone()[0]
    config = get(db, "config", {})
    return dict(
        as_of=now, runs=runs, requests=requests, active=active,
        next=dict(runnable=next_run[0] if next_run else None, queued_consultation=pending,
                  running=[r[0] for r in db.execute("SELECT id FROM runs WHERE state='running'")]),
        events=events[:100], cursor=events[:100][-1]["seq"] if events else after, more=len(events) > 100,
        limits=_numbers({**config, **get(db, "limits", {})}), remaining_ticks=get(db, "remaining_ticks"), reserved_ticks=reserved or 0,
        failures=failures, latest_claims=latest, latest_evidence=evidence,
        last_audit=last[0] if last else None,
        weekly=dict(days=days, since=since, verdicts=verdicts, audits=audits, activity=activity,
                    single_origin_runs=single_origin, fresh_tests=sum(c["fresh"] for c in weekly),
                    worker_slot_seconds=round(worker_seconds or 0, 3)),
        consultations=consultations, comparison=comparison,
    )
