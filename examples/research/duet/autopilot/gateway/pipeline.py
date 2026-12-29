"""Finite, researcher-authored Autopilot queue in the workstation ledger.

Called under Coordinator.transaction. A queue edit never operates on a job.
Only the worker may turn a waiting proposal into a normal ERG admission.
"""
import json
import secrets

from . import forecast, panel, wire
from .policy import authorized_principal, deadline

LIMIT = 64
SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline_heads (
  owner TEXT PRIMARY KEY, revision INTEGER NOT NULL, pause_reason TEXT,
  active_id TEXT, waiting BLOB NOT NULL, turn INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS pipeline_items (
  id TEXT PRIMARY KEY, owner TEXT NOT NULL, entry BLOB NOT NULL, digest TEXT NOT NULL,
  state TEXT NOT NULL, job_id TEXT UNIQUE REFERENCES jobs(id), created TEXT NOT NULL,
  updated TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pipeline_log (
  seq INTEGER PRIMARY KEY, owner TEXT NOT NULL, revision INTEGER NOT NULL,
  request_id TEXT, digest TEXT, receipt BLOB NOT NULL,
  UNIQUE(owner,revision), UNIQUE(owner,request_id));
"""


def _head(db, owner):
    row = db.execute("SELECT * FROM pipeline_heads WHERE owner=?", (owner,)).fetchone()
    if row is None:
        return dict(revision=0, pause_reason=None, active_id=None, waiting=[])
    return dict(revision=row["revision"], pause_reason=row["pause_reason"],
                active_id=row["active_id"], waiting=json.loads(row["waiting"]))


def _record(db, owner, head, now, action, ids, reason, *, request_id=None, digest=None):
    head["revision"] += 1
    receipt = dict(revision=head["revision"], action=action, item_ids=ids, reason=reason,
                   request_id=request_id, at=panel.utc(now))
    if action == "move":
        receipt["position"] = head["waiting"].index(ids[0])
    change = db.execute("""INSERT INTO pipeline_log(owner,revision,request_id,digest,receipt)
                           VALUES(?,?,?,?,?)""",
                        (owner, head["revision"], request_id, digest, wire.encode(receipt)))
    db.execute("""INSERT INTO pipeline_heads VALUES(?,?,?,?,?,?)
                  ON CONFLICT(owner) DO UPDATE SET revision=excluded.revision,
                    pause_reason=excluded.pause_reason, active_id=excluded.active_id,
                    waiting=excluded.waiting, turn=excluded.turn""",
               (owner, head["revision"], head["pause_reason"], head["active_id"],
                wire.encode(head["waiting"]), change.lastrowid))
    return receipt


def _entry(row):
    if wire.sha(row["entry"]) != row["digest"]:
        wire.fail(503, "pipeline_integrity", "The saved proposal failed verification.")
    return json.loads(row["entry"])


def _require_writer(policy, owner, now):
    current = authorized_principal(policy, owner, now)
    if not {"read", "submit", "control"} <= current.scopes:
        wire.fail(403, "missing_scope", "Pipeline edits require read, submit and control.")


def _grant(policy, owner, entry, now):
    native = entry["proposal"]["template"] == panel.REAL
    grant = policy.get("native_grants" if native else "grants", {}).get(entry["grant_id"])
    if not grant or grant["principal"] != owner or now >= deadline(grant["expires_at"]):
        wire.fail(403, "invalid_grant", "A current grant for this route is required.")
    if native and grant.get("native_limits", {}).get("autonomous_followup") is not True:
        wire.fail(403, "grant_template", "The native grant excludes unattended follow-up.")
    if not native and panel.FIXTURE not in grant.get("templates", [panel.FIXTURE]):
        wire.fail(403, "grant_template", "The grant excludes this template.")
    return grant


def _check(service, policy, owner, entry, now, *, preview=False):
    if entry["source_revision"] != service.revision:
        wire.fail(409, "source_changed", "Check the current host revision before scheduling.")
    proposal = entry["proposal"]
    template = proposal["template"]
    capabilities = service.capabilities(policy, now)
    route = next((t for t in capabilities["templates"] if t["template"] == template), None)
    if not route or not route["enabled"] or route["engine_sha256"] != proposal["engine_sha256"]:
        wire.fail(422, "capability_unavailable", "The selected template and engine must be enabled.")
    grant = _grant(policy, owner, entry, now)
    if preview:
        # Pure compilation, with no ledger allocation. Never infer support for
        # CPU-only variants from an enabled vector4 route.
        if (proposal["parent_job_id"] is None) != (proposal["parent_snapshot_id"] is None):
            wire.fail(422, "incomplete_parent", "A parent binds both job and snapshot IDs.")
        if proposal["design_role"] == "replication" and proposal["parent_job_id"] is None:
            wire.fail(422, "missing_parent", "Replication requires a verified parent snapshot.")
        if template == panel.REAL:
            from .native import compile_plan
            # Validate the condition set without expanding millions of assignments
            # under the HTTP lock. PanelParameters bounds the cohort at 8192.
            p = proposal["parameters"]
            ticks = p["founders"] * len(p["arms"]) * (p["prefix_ticks"] + p["challenge_ticks"])
            if ticks > proposal["budget"]["max_logical_world_ticks"]:
                wire.fail(422, "insufficient_budget", "The proposal exceeds its logical tick budget.")
            sample = dict(proposal, parameters=dict(p, founders=1))
            compile_plan(sample, "plan-preview", now, service.revision)
        else:
            panel.compile_fixture(proposal, 0, "plan-preview", now, service.revision)
    return grant


def edit(service, policy, owner, body, now):
    db = service.db
    _require_writer(policy, owner, now)
    request_id = body["request_id"]
    digest = wire.sha(wire.encode(body))
    prior = db.execute("SELECT * FROM pipeline_log WHERE owner=? AND request_id=?",
                       (owner, request_id)).fetchone()
    if prior:
        for entry in body.get("entries", []):
            _grant(policy, owner, entry, now)
        if prior["digest"] != digest:
            wire.fail(409, "conflicting_replay", "This request ID already binds another edit.")
        return json.loads(prior["receipt"])
    head = _head(db, owner)
    if head["revision"] != body["expected_revision"]:
        wire.fail(409, "stale_revision", "Read the current pipeline before editing.",
                  revision=head["revision"])
    action = body["action"]
    if action not in ("pause", "remove", "clear") and policy.get("pipeline_enabled") is not True:
        wire.fail(503, "pipeline_disabled", "Unattended dispatch is disabled on this host.")
    waiting = head["waiting"]
    target = body.get("item_id")
    ids = []
    position = len(waiting)
    if target:
        if target not in waiting:
            wire.fail(409, "not_waiting", "Only waiting items can be edited.")
        position = waiting.index(target)
        waiting.pop(position)
        ids.append(target)
    if action == "clear":
        ids = waiting[:]
        waiting.clear()
    if action in ("clear", "remove", "replace"):
        db.executemany("UPDATE pipeline_items SET state='removed',updated=? WHERE owner=? AND id=?",
                       [(panel.utc(now), owner, item) for item in ids])
    if action in ("append", "replace"):
        entries = body["entries"]
        if len(waiting) + len(entries) > LIMIT:
            wire.fail(409, "pipeline_full", "At most 64 items can wait for admission.")
        for entry in entries:
            _check(service, policy, owner, entry, now, preview=True)
            item = "item-" + secrets.token_hex(16)
            data = wire.encode(entry)
            db.execute("INSERT INTO pipeline_items VALUES(?,?,?,?,'waiting',NULL,?,?)",
                       (item, owner, data, wire.sha(data), panel.utc(now), panel.utc(now)))
            waiting.insert(position, item)
            position += 1
            ids.append(item)
    elif action == "move":
        if body["position"] > len(waiting):
            wire.fail(422, "invalid_position", "Position is outside the waiting list.")
        waiting.insert(body["position"], target)
    elif action == "pause":
        head["pause_reason"] = head["pause_reason"] or "researcher_pause"
    elif action == "resume":
        head["pause_reason"] = None
    return _record(db, owner, head, now, action, ids, body["reason"],
                   request_id=request_id, digest=digest)


def _dispatch(service, policy, owner, item, now):
    """Reuse the installed preflight compiler and submitter inside one savepoint."""
    _require_writer(policy, owner, now)
    if policy["emergency_stop"]:
        wire.fail(503, "admission_closed", "The owner closed admission.")
    row = service.row("pipeline_items", owner, item)
    if row["state"] != "waiting" or row["job_id"]:
        wire.fail(409, "pipeline_integrity", "Unexpected pipeline state.")
    entry = _entry(row)
    _check(service, policy, owner, entry, now)
    # Separate internal preflight and admission receipts from client retries.
    key = secrets.token_hex(16)
    preflight = dict(request_id="freeze-" + key, proposal=entry["proposal"])
    accepted = service.mutate(owner, policy, "preflight_experiment", None, preflight, now)
    command = service.row("commands", owner, accepted["command_id"])
    service.freeze(command, policy, now)
    settled = service.row("commands", owner, command["id"])
    if settled["state"] != "applied":
        wire.fail(422, json.loads(settled["error"])["code"], "Preflight rejected this proposal.")
    frozen = service.row("plans", owner, settled["plan_id"])
    plan = json.loads(frozen["payload"])
    if not service.plan_valid(plan, frozen["native"]) or plan["proposal"] != entry["proposal"]:
        wire.fail(503, "plan_integrity", "The frozen plan differs from the waiting proposal.")
    submit = dict(request_id="admit-" + key, plan_id=plan["id"], plan_sha256=plan["plan_sha256"],
                  grant_id=entry["grant_id"])
    receipt = service.mutate(owner, policy, "submit_experiment", None, submit, now)
    service.db.execute("UPDATE pipeline_items SET job_id=?,state='active',updated=? WHERE id=?",
                       (receipt["job_id"], panel.utc(now), item))


def _verified(service, record, row, job):
    if job["audit_state"] != "verified_complete" or not job["verified_receipt_sha256"]:
        return False
    entry = _entry(record)
    proposal = entry["proposal"]
    frozen = service.row("plans", record["owner"], row["plan_id"])
    plan = json.loads(frozen["payload"])
    snapshot = service.snapshot(row, job["latest_snapshot_id"])
    return (service.plan_valid(plan, frozen["native"])
            and plan["proposal"] == proposal and plan["id"] == job["plan_id"] == row["plan_id"]
            and plan["plan_sha256"] == job["plan_sha256"]
            and record["job_id"] == job["id"] == row["id"]
            and row["grant_id"] == entry["grant_id"]
            and job["source_revision"] == entry["source_revision"] == plan["source_revision"]
            and job["engine_sha256"] == proposal["engine_sha256"] == plan["engine_sha256"]
            and job["template_or_analysis"] == proposal["template"]
            and snapshot["audit_state"] == "verified_complete"
            and snapshot["native_receipt_sha256"] == job["verified_receipt_sha256"]
            and snapshot["snapshot_id"] == job["latest_snapshot_id"]
            and snapshot["job_id"] == row["id"]
            and snapshot["plan_sha256"] == job["plan_sha256"]
            and snapshot["source_revision"] == job["source_revision"]
            and snapshot["committed_rows"] == snapshot["assigned_rows"]
            == job["progress"]["assigned_rows"] == job["progress"]["committed_rows"]
            == plan["estimate"]["assigned_rows"]
            and snapshot["missing_rows"] == 0)


def _finish(service, owner, head, now):
    item = head["active_id"]
    record = service.row("pipeline_items", owner, item)
    row = service.row("jobs", owner, record["job_id"])
    job = json.loads(row["payload"])
    state = job["state"]
    if state != row["state"]:
        wire.fail(409, "pipeline_integrity", "The terminal job state differs from its ledger.")
    reason = state
    if state == "completed":
        if not _verified(service, record, row, job):
            state = reason = "unverified"
        elif _entry(record)["review_after"]:
            reason = "review_requested"
    if reason != "completed":
        head["pause_reason"] = reason
    head["active_id"] = None
    service.db.execute("UPDATE pipeline_items SET state=?,updated=? WHERE id=?",
                       (state, panel.utc(now), item))
    _record(service.db, owner, head, now, "finish", [item], reason)


def tick(service, policy, now):
    """One transition per scheduler pass. Held jobs retain their slot across restarts."""
    db = service.db
    row = db.execute("""
        SELECT h.owner FROM pipeline_heads h
        LEFT JOIN pipeline_items i ON i.id=h.active_id
        LEFT JOIN jobs j ON j.id=i.job_id
        WHERE (h.active_id IS NOT NULL AND j.state IN ('completed','cancelled','failed','quarantined'))
           OR (h.active_id IS NULL AND h.pause_reason IS NULL AND h.waiting!=? AND ?)
        ORDER BY h.turn LIMIT 1""", (wire.encode([]), policy.get("pipeline_enabled") is True)).fetchone()
    if not row:
        return
    owner = row["owner"]
    head = _head(db, owner)
    item = head["active_id"] or head["waiting"][0]
    db.execute("SAVEPOINT pipeline_step")
    try:
        if head["active_id"]:
            _finish(service, owner, head, now)
        else:
            _dispatch(service, policy, owner, item, now)
            head["active_id"] = head["waiting"].pop(0)
            _record(db, owner, head, now, "dispatch", [item], "admitted")
    except (wire.Error, KeyError, ValueError, TypeError) as error:
        # Roll back even plan allocation and command receipts on failed admission.
        db.execute("ROLLBACK TO pipeline_step")
        head = _head(db, owner)
        if head["active_id"]:
            # A corrupt/missing terminal snapshot cannot be retried as new science.
            db.execute("UPDATE pipeline_items SET state='unverified',updated=? WHERE id=?",
                       (panel.utc(now), item))
            head["active_id"] = None
        reason = error.code if isinstance(error, wire.Error) else "pipeline_integrity"
        head["pause_reason"] = reason
        _record(db, owner, head, now, "hold", [item], reason)
    finally:
        db.execute("RELEASE pipeline_step")


def brief(service, owner, policy):
    head = _head(service.db, owner)
    active = head["active_id"]
    job_id = service.row("pipeline_items", owner, active)["job_id"] if active else None
    return dict(enabled=policy.get("pipeline_enabled") is True, revision=head["revision"],
                pause_reason=head["pause_reason"], active_job_id=job_id, waiting=len(head["waiting"]))


def detail(service, owner, item):
    row = service.row("pipeline_items", owner, item)
    return dict(id=item, entry=_entry(row), entry_sha256=row["digest"], state=row["state"],
                job_id=row["job_id"], created_at=row["created"], updated_at=row["updated"])


def read(service, owner, policy, query, now):
    db = service.db
    head = _head(db, owner)
    info = brief(service, owner, policy)
    # Default to the latest changes. A client with a saved revision can page forward.
    after = query.get("after_revision", max(0, head["revision"] - 10))
    changes = [json.loads(row[0]) for row in db.execute(
        "SELECT receipt FROM pipeline_log WHERE owner=? AND revision>? ORDER BY revision LIMIT 10",
        (owner, after))]
    stamp = db.execute("SELECT value FROM metadata WHERE key='heartbeat'").fetchone()
    fresh = bool(stamp and 0 <= now - float(stamp[0]) < 15)
    open_queue = info["enabled"] and not info["pause_reason"] and not policy["emergency_stop"]
    ids = ([head["active_id"]] if head["active_id"] else []) + head["waiting"]
    items = []
    elapsed_cap = 0
    seconds = 0
    eta = now
    for item in ids:
        row = service.row("pipeline_items", owner, item)
        entry = _entry(row)
        proposal = entry["proposal"]
        job = json.loads(service.row("jobs", owner, row["job_id"])["payload"]) if row["job_id"] else None
        progress = job["progress"] if job else None
        prediction = forecast.estimate(db, owner, proposal, job, now=now)
        duration = prediction["seconds"]
        elapsed_cap += prediction["cap_seconds"]
        seconds = seconds + duration if seconds is not None and duration is not None else None
        holds = [h["code"] for h in job["holds"]] if job else []
        if not job:
            try:
                _require_writer(policy, owner, now)
                grant = _check(service, policy, owner, entry, now)
                if eta is not None and eta >= deadline(grant["expires_at"]):
                    holds.append("expires_before_start")
            except wire.Error as error:
                holds.append(error.code)
            if not open_queue or (proposal["template"] == panel.FIXTURE and not policy["admission_enabled"]):
                eta = None
        if holds or not fresh or (job and job["state"] != "running"):
            eta = None
        if duration is None or duration > prediction["cap_seconds"]:
            eta = None
        if eta is not None:
            eta += duration
        p = proposal["parameters"]
        items.append(dict(id=item, job_id=row["job_id"], question=proposal["question"][:160],
                          state=job["state"] if job else "waiting", template=proposal["template"],
                          review_after=entry["review_after"], estimate=prediction,
                          estimated_finish_at=panel.utc(eta) if eta is not None else None,
                          assigned_rows=p["founders"] * len(p["arms"]),
                          committed_rows=progress["committed_rows"] if job else 0,
                          holds=holds))
        if entry["review_after"]:
            eta = None
    return dict(**info, observed_at=panel.utc(now), source_revision=service.revision,
                worker_fresh=fresh, items=items, remaining_seconds=seconds,
                remaining_cap_seconds=elapsed_cap, changes=changes,
                more_changes=bool(changes and changes[-1]["revision"] < head["revision"]))
