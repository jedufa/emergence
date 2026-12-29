"""Finite, researcher-authored Autopilot queue in the workstation ledger.

Called under Coordinator.transaction. A queue edit never operates on a job.
Only the worker may turn a waiting proposal into a normal ERG admission.
"""
import json
import secrets
import math

from . import cpu_science as cpu, forecast, panel, wire
from .policy import authorized_principal, deadline

LIMIT = 64
SCHEMA = cpu.SCHEMA + """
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
    if cpu.matches(entry):
        return cpu.authorize(policy, owner, entry, now)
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
    service.d2.guard(proposal)
    template = proposal["template"]
    if entry.get("independent") and ("depends_on" in entry or proposal.get("parent_job_id")):
        wire.fail(422, "dependent_work", "A follow-up cannot bypass review as independent work.")
    if cpu.matches(entry):
        return cpu.authorize(policy, owner, entry, now)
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
            if "depends_on" in entry:
                parent = service.row("pipeline_items", owner, entry["depends_on"])
                if parent["state"] == "removed" or parent["id"] in ids:
                    wire.fail(409, "removed_parent", "Choose a retained dependency.")
                if "min_positive_pairs" in entry and cpu.matches(_entry(parent)):
                    wire.fail(422, "invalid_condition", "Positive pairs require a matched panel.")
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
        head["pause_reason"] = "researcher_pause"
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
    if cpu.matches(entry):
        cpu.admit(service.db, owner, item, entry, policy, now)
        return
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
        if reason != "review_requested" or not head["pause_reason"]:
            head["pause_reason"] = reason
    head["active_id"] = None
    service.db.execute("UPDATE pipeline_items SET state=?,updated=? WHERE id=?",
                       (state, panel.utc(now), item))
    _record(service.db, owner, head, now, "finish", [item], reason)


def _cpu_tick(service, policy, now):
    db = service.db
    row = db.execute("SELECT * FROM pipeline_cpu WHERE finished IS NULL").fetchone()
    if not row:
        return None
    owner, item = row["owner"], row["item"]
    record = service.row("pipeline_items", owner, item)
    try:
        entry = _entry(record)
        result = cpu.poll(service, policy, row, entry, now)
    except (wire.Error, KeyError, ValueError, TypeError):
        entry = {"review_after": True}
        result = cpu.abort(service, "pipeline_integrity")
    if result is None:
        return row
    if getattr(service, "cpu_process", None):
        service.cpu_process[1].close()
        service.cpu_process = None
    result.update(elapsed_seconds=max(0, now-row["started"]), entry_sha256=record["digest"])
    data = wire.encode(result)
    db.execute("UPDATE pipeline_cpu SET finished=?,evidence=?,digest=? WHERE item=?",
               (now, data, wire.sha(data), item))
    state = "completed" if result["audit_state"] == "verified_complete" else "failed"
    db.execute("UPDATE pipeline_items SET state=?,updated=? WHERE id=?", (state, panel.utc(now), item))
    head = _head(db, owner)
    reason = result.get("reason", "review_requested" if entry["review_after"] else state)
    if reason != "completed":
        if reason != "review_requested" or not head["pause_reason"]:
            head["pause_reason"] = reason
    _record(db, owner, head, now, "finish", [item], reason)
    return None


def _dependency(service, owner, entry):
    if "depends_on" not in entry:
        return "ready"
    parent = service.row("pipeline_items", owner, entry["depends_on"])
    if parent["state"] in ("waiting", "active"):
        return "waiting"
    if parent["state"] != "completed":
        return "dependency_unavailable"
    if cpu.matches(_entry(parent)):
        proof = cpu.evidence(service.db, parent["id"])
        if not proof or proof["audit_state"] != "verified_complete" or proof["entry_sha256"] != parent["digest"]:
            return "dependency_unverified"
    else:
        row = service.row("jobs", owner, parent["job_id"])
        job = json.loads(row["payload"])
        if not _verified(service, parent, row, job):
            return "dependency_unverified"
        if "min_positive_pairs" in entry:
            summary = service.snapshot(row, job["latest_snapshot_id"])
            if summary["contradictions"] or not summary["contrasts"]:
                return "review_controls"
            if summary["contrasts"][0]["positive_pairs"] < entry["min_positive_pairs"]:
                return "below_threshold"
    return "ready"


def _candidate(service, owner, head, active_cpu):
    # Sequential by default. Only explicitly independent work can pass a busy
    # lane or a scientific review. An operator pause closes both lanes.
    review = head["pause_reason"] == "review_requested"
    if head["pause_reason"] and not review:
        return None
    busy = head["active_id"] or (active_cpu and active_cpu["owner"] == owner)
    for position, item in enumerate(head["waiting"]):
        entry = _entry(service.row("pipeline_items", owner, item))
        if (busy or review or position) and not entry.get("independent"):
            continue
        occupied = active_cpu if cpu.matches(entry) else head["active_id"]
        if occupied:
            continue
        parent = entry.get("depends_on")
        if parent and (parent == head["active_id"] or (active_cpu and parent == active_cpu["item"])):
            continue
        return item
    return None


def tick(service, policy, now):
    """Advance the existing queue, with at most one running CPU child on the host."""
    db = service.db
    active_cpu = _cpu_tick(service, policy, now)
    rows = db.execute("""
        SELECT h.owner,j.state FROM pipeline_heads h
        LEFT JOIN pipeline_items i ON i.id=h.active_id
        LEFT JOIN jobs j ON j.id=i.job_id
        WHERE j.state IN ('completed','cancelled','failed','quarantined')
           OR (h.waiting!=? AND ?) ORDER BY h.turn""",
        (wire.encode([]), policy.get("pipeline_enabled") is True)).fetchall()
    for row in rows:
        owner = row["owner"]
        head = _head(db, owner)
        finishing = row["state"] in ("completed", "cancelled", "failed", "quarantined")
        item = head["active_id"] if finishing else head["waiting"][0]
        db.execute("SAVEPOINT pipeline_step")
        try:
            if finishing:
                _finish(service, owner, head, now)
            else:
                candidate = _candidate(service, owner, head, active_cpu)
                if candidate is None:
                    continue
                item = candidate
                entry = _entry(service.row("pipeline_items", owner, item))
                condition = _dependency(service, owner, entry)
                if condition == "waiting":
                    wire.fail(409, "dependency_order", "Move the prerequisite before this item.")
                if condition == "below_threshold":
                    db.execute("UPDATE pipeline_items SET state='skipped',updated=? WHERE id=?",
                               (panel.utc(now), item))
                    head["waiting"].remove(item)
                    _record(db, owner, head, now, "finish", [item], condition)
                else:
                    if condition != "ready":
                        wire.fail(409, condition, "Inspect prerequisite evidence.")
                    _dispatch(service, policy, owner, item, now)
                    if not cpu.matches(entry):
                        head["active_id"] = item
                    head["waiting"].remove(item)
                    _record(db, owner, head, now, "dispatch", [item], "admitted")
        except (wire.Error, KeyError, ValueError, TypeError) as error:
            db.execute("ROLLBACK TO pipeline_step")
            head = _head(db, owner)
            if finishing:
                db.execute("UPDATE pipeline_items SET state='unverified',updated=? WHERE id=?",
                           (panel.utc(now), item))
                head["active_id"] = None
            reason = error.code if isinstance(error, wire.Error) else "pipeline_integrity"
            head["pause_reason"] = reason
            _record(db, owner, head, now, "hold", [item], reason)
        finally:
            db.execute("RELEASE pipeline_step")
        return


def brief(service, owner, policy):
    head = _head(service.db, owner)
    running = service.db.execute("SELECT item FROM pipeline_cpu WHERE owner=? AND finished IS NULL",
                                 (owner,)).fetchone()
    active = head["active_id"]
    job_id = service.row("pipeline_items", owner, active)["job_id"] if active else None
    return dict(active_cpu_item_id=running["item"] if running else None, enabled=policy.get("pipeline_enabled") is True, revision=head["revision"],
                pause_reason=head["pause_reason"], active_job_id=job_id, waiting=len(head["waiting"]))


def detail(service, owner, item, policy, now):
    row = service.row("pipeline_items", owner, item)
    if cpu.matches(_entry(row)):
        cpu.authorize(policy, owner, _entry(row), now, historical=True)
    evidence = cpu.evidence(service.db, item)
    extra = {"evidence": evidence} if evidence else {}
    return dict(**extra, id=item, entry=_entry(row), entry_sha256=row["digest"], state=row["state"],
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
    open_queue = info["enabled"] and not policy["emergency_stop"]
    ids = ([head["active_id"]] if head["active_id"] else []) + head["waiting"]
    active_cpu = db.execute("SELECT * FROM pipeline_cpu WHERE owner=? AND finished IS NULL", (owner,)).fetchone()
    if active_cpu:
        ids.insert(0, active_cpu["item"])
    items = []
    elapsed_cap = 0
    seconds = 0
    clocks = {"gpu": now, "cpu": now}
    finish = {}
    review = info["pause_reason"] == "review_requested"
    for item in ids:
        row = service.row("pipeline_items", owner, item)
        entry = _entry(row)
        proposal = entry["proposal"]
        job = json.loads(service.row("jobs", owner, row["job_id"])["payload"]) if row["job_id"] else None
        progress = job["progress"] if job else None
        is_cpu = cpu.matches(entry)
        running = active_cpu if active_cpu and active_cpu["item"] == item else None
        prediction = (cpu.estimate(db, owner, entry, running, now) if is_cpu
                      else forecast.estimate(db, owner, proposal, job, now=now))
        duration = prediction["seconds"]
        elapsed_cap += prediction["cap_seconds"]
        seconds = seconds + duration if seconds is not None and duration is not None else None
        holds = [h["code"] for h in job["holds"]] if job else []
        p = proposal["parameters"]
        state = job["state"] if job else ("running" if running else "waiting")
        backend = "gpu" if proposal["template"] == panel.REAL else "cpu"
        independent = entry.get("independent", False)
        start = clocks[backend]
        if state == "waiting":
            if not independent:
                start = max(clocks.values()) if None not in clocks.values() else None
            if (not open_queue or (info["pause_reason"] and not (review and independent))
                    or (review and not independent)
                    or (proposal["template"] == panel.FIXTURE and not policy["admission_enabled"])):
                start = None
            if "depends_on" in entry:
                parent = entry["depends_on"]
                if parent in finish:
                    boundary = finish[parent]
                    start = max(start, boundary) if start is not None and boundary is not None else None
                    if "min_positive_pairs" in entry:
                        start = None
                elif parent in ids:
                    holds.append("dependency_order")
                else:
                    try:
                        condition = _dependency(service, owner, entry)
                        if condition != "ready":
                            holds.append(condition)
                    except (wire.Error, KeyError, ValueError, TypeError):
                        holds.append("dependency_unverified")
            try:
                _require_writer(policy, owner, now)
                grant = _check(service, policy, owner, entry, now)
                if start is not None:
                    expires = deadline(grant["expires_at"])
                    if start >= expires:
                        holds.append("expires_before_start")
                    elif is_cpu and start + proposal["budget"]["max_elapsed_seconds"] > expires:
                        # CPU admission requires the full allowance, even for a shorter forecast.
                        holds.append("grant_expiring")
            except wire.Error as error:
                holds.append(error.code)
        if running:
            prediction["cap_seconds"] = max(0, math.ceil(running["deadline"]-now))
            if not getattr(service, "cpu_process", None) and not cpu.storage_ready():
                holds.append("cpu_storage_pressure")
        if holds or not fresh or (job and job["state"] != "running"):
            start = None
        if duration is None or duration > prediction["cap_seconds"]:
            start = None
        eta = start + duration if start is not None else None
        finish[item] = clocks[backend] = eta
        items.append(dict(backend=backend, cpu_workers=1, gpu_devices=int(backend=="gpu"),
                          budget=proposal["budget"], independent=entry.get("independent", False),
                          depends_on=entry.get("depends_on"), id=item, job_id=row["job_id"], question=proposal["question"][:160],
                          state=state, template=proposal["template"],
                          review_after=entry["review_after"], estimate=prediction,
                          estimated_finish_at=panel.utc(eta) if eta is not None else None,
                          assigned_rows=1 if is_cpu else p["founders"] * len(p["arms"]),
                          committed_rows=progress["committed_rows"] if job else 0,
                          holds=holds))
        if entry["review_after"]:
            review = True
    recent = [dict(id=r["id"], state=r["state"], job_id=r["job_id"], updated_at=r["updated"],
                   question=_entry(r)["proposal"]["question"][:160])
              for r in db.execute("""SELECT * FROM pipeline_items WHERE owner=?
                AND state IN ('completed','failed','unverified','skipped','cancelled','quarantined')
                ORDER BY updated DESC,rowid DESC LIMIT 16""", (owner,))]
    eta = max(clocks.values()) if None not in clocks.values() else None
    if any(i["independent"] for i in items):
        seconds = round(eta-now) if eta is not None else None
    return dict(**info, recent=recent, cpu_templates=cpu.catalogue(policy, owner, now),
                estimated_finish_at=panel.utc(eta) if items and eta is not None else None, observed_at=panel.utc(now), source_revision=service.revision,
                worker_fresh=fresh, items=items, remaining_seconds=seconds,
                remaining_cap_seconds=elapsed_cap, changes=changes,
                more_changes=bool(changes and changes[-1]["revision"] < head["revision"]))
