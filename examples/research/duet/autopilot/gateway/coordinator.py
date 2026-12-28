"""Durable typed commands and a bounded synthetic executor.

The only executable template in this module is a deterministic fixture.
Native roots and credentials cannot enter through a researcher request.
"""
import base64
from contextlib import contextmanager
import fcntl
import json
import math
import os
import re
from pathlib import Path
import secrets
import sqlite3
import threading
import time

from . import grants, native, panel, wire
from .policy import BUDGETS, deadline, grant_for

SCHEMA = """
CREATE TABLE IF NOT EXISTS relay_nonces (nonce TEXT PRIMARY KEY, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS commands (
  seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, owner TEXT NOT NULL,
  op TEXT NOT NULL, request_id TEXT NOT NULL, digest TEXT NOT NULL,
  body BLOB NOT NULL, receipt BLOB NOT NULL, state TEXT NOT NULL,
  updated REAL NOT NULL, error BLOB, plan_id TEXT,
  UNIQUE(owner, op, request_id));
CREATE TABLE IF NOT EXISTS plans (
  id TEXT PRIMARY KEY, owner TEXT NOT NULL, expires REAL NOT NULL,
  payload BLOB NOT NULL, native BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
  seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, owner TEXT NOT NULL,
  plan_id TEXT UNIQUE REFERENCES plans(id), grant_id TEXT, state TEXT NOT NULL,
  budget BLOB NOT NULL, payload BLOB NOT NULL, analysis BLOB, deadline REAL NOT NULL);
CREATE TABLE IF NOT EXISTS batches (
  job_id TEXT NOT NULL REFERENCES jobs(id), start INTEGER NOT NULL,
  generation INTEGER NOT NULL, rows BLOB NOT NULL, digest TEXT NOT NULL,
  PRIMARY KEY(job_id,start));
CREATE TABLE IF NOT EXISTS events (
  seq INTEGER PRIMARY KEY, owner TEXT NOT NULL, job_id TEXT, payload BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS snapshots (
  id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id), payload BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS artifacts (
  seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, job_id TEXT NOT NULL REFERENCES jobs(id),
  snapshot_id TEXT NOT NULL REFERENCES snapshots(id), expires REAL NOT NULL,
  payload BLOB NOT NULL, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS native_attempts (
  id TEXT PRIMARY KEY, grant_id TEXT NOT NULL, job_id TEXT NOT NULL, started REAL NOT NULL,
  reserved_gpu REAL NOT NULL, reserved_wall REAL NOT NULL, charged_gpu REAL, elapsed REAL,
  status TEXT NOT NULL, reserved_storage INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS observed_campaigns (
  job_id TEXT PRIMARY KEY REFERENCES jobs(id), last_seen REAL NOT NULL, report_sha256 TEXT);
CREATE TABLE IF NOT EXISTS observed_roots (
  job_id TEXT PRIMARY KEY REFERENCES observed_campaigns(job_id),
  folder TEXT NOT NULL, manifest_sha256 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS imports (
  owner TEXT NOT NULL, receipt TEXT NOT NULL, job_id TEXT NOT NULL REFERENCES jobs(id),
  PRIMARY KEY(owner,receipt));
CREATE TABLE IF NOT EXISTS cursors (
  id TEXT PRIMARY KEY, owner TEXT NOT NULL, route TEXT NOT NULL,
  filters BLOB NOT NULL, position INTEGER NOT NULL, watermark INTEGER NOT NULL, expires REAL NOT NULL);
CREATE INDEX IF NOT EXISTS commands_state ON commands(state, seq);
CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner, seq);
CREATE INDEX IF NOT EXISTS jobs_expiry ON jobs(state,deadline);
CREATE INDEX IF NOT EXISTS jobs_grant ON jobs(grant_id);
CREATE INDEX IF NOT EXISTS events_owner ON events(owner, seq);
CREATE INDEX IF NOT EXISTS artifacts_expiry ON artifacts(expires);
CREATE INDEX IF NOT EXISTS artifacts_scope ON artifacts(job_id,snapshot_id,seq);
CREATE INDEX IF NOT EXISTS cursors_expiry ON cursors(expires);
"""
SCHEMA += grants.SCHEMA
TERMINAL = frozenset({"completed", "cancelled", "failed", "quarantined"})
ACTIVE = frozenset({"running", "queued", "held"})
COMMAND_LIMIT = 20
PAGE_TTL = 3600


def identity(prefix):
    return prefix + "-" + secrets.token_hex(16)


def hold(code, message):
    return dict(code=code, message=message, retryable=True)


def owned(row):
    if row is None:
        wire.fail(404, "not_found", "Resource unavailable.")
    return row


def job_document(row):
    job = json.loads(row["payload"])
    eta = job["progress"]["eta_seconds"]
    if isinstance(eta, float):
        # Earlier observers stored the native producer's fractional estimate.
        job["progress"]["eta_seconds"] = math.ceil(eta)
    return job


class Coordinator:
    def __init__(self, root, policy, *, clock=time.time, revision=None):
        self.root = Path(root)
        self.policy = policy
        self.clock = clock
        self.revision = revision or panel.source_revision()
        self.mutex = threading.RLock()
        self.lock = None
        self.db = None
        self.monitoring = None
        self.native_worker = None

    def __enter__(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.root.lstat()
        if self.root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("gateway state directory must be owner-only")
        lock = self.root / "coordinator.lock"
        self.lock = os.fdopen(os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+b")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            database = self.root / "gateway.sqlite"
            if database.is_symlink():
                raise ValueError("gateway database cannot be a symbolic link")
            self.db = sqlite3.connect(database, check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA synchronous=FULL")
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                self.db.executescript("BEGIN IMMEDIATE; " + SCHEMA + "PRAGMA user_version=1; COMMIT;")
            elif version == 1:
                # The old binary can reopen this additive schema after rollback.
                self.db.executescript("BEGIN IMMEDIATE; " + SCHEMA + "COMMIT;")
            else:
                raise ValueError("unsupported gateway state schema")
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        try:
            if self.db is not None:
                self.db.close()
        finally:
            self.db = None
            self.lock.close()

    @contextmanager
    def transaction(self):
        with self.mutex:
            self.db.execute("BEGIN IMMEDIATE")
            with self.db:
                yield

    def row(self, table, owner, identifier):
        # Table names come only from the fixed route methods below.
        return owned(self.db.execute(f"SELECT * FROM {table} WHERE owner=? AND id=?",
                                     (owner, identifier)).fetchone())

    def visible_job(self, owner, policy, identifier):
        if identifier in policy.get("read_access", {}).get(owner, ()):
            return owned(self.db.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone())
        return self.row("jobs", owner, identifier)

    def request(self, principal, policy, spec, path_id, query, raw):
        operation = spec["operationId"]
        if spec["x-required-scope"] not in principal.scopes:
            wire.fail(403, "missing_scope", "The requested operation is outside the credential scope.")
        now = self.clock()
        body = None
        if "requestBody" in spec:
            body = wire.decode(raw)
            wire.validate(spec["requestBody"]["content"]["application/json"]["schema"], body)
        with self.transaction():
            base_policy = policy
            policy = grants.active_policy(self.db, policy, now)
            if body is not None:
                try:
                    if operation == "request_grant":
                        return 202, grants.request_grant(self.db, base_policy, principal.id, body, now)
                    return 202, self.mutate(principal.id, policy, operation, path_id, body, now)
                except wire.Error as error:
                    error.request_id = body["request_id"]
                    raise
            if raw:
                wire.fail(400, "unexpected_body", "Read requests have no body.")
            return 200, self.read(principal.id, policy, operation, path_id, query, now)

    def mutate(self, owner, policy, operation, target, body, now):
        request_id = body["request_id"]
        digest = wire.sha(wire.encode([operation, target, body]))
        prior = self.db.execute("SELECT digest,receipt,body FROM commands WHERE owner=? AND op=? AND request_id=?",
                                (owner, operation, request_id)).fetchone()
        if prior is not None:
            original = json.loads(prior["body"])
            if "grant_id" in original:
                grant_for(policy, owner, original["grant_id"], now)
            if operation == "renew_summary_artifact":
                self.artifact_authority(owner, policy, target, now)
            if operation == "control_job":
                previous = json.loads(prior["receipt"])
                previous_job = self.row("jobs", owner, previous["job_id"])
                grant_for(policy, owner, previous_job["grant_id"], now)
            if prior["digest"] != digest:
                wire.fail(409, "conflicting_replay", "The request ID already binds a different command.")
            return json.loads(prior["receipt"])
        command = identity("command")
        job = None
        plan_id = None
        state = "applied"
        if operation == "preflight_experiment":
            if body["proposal"]["template"] == panel.REAL:
                if not native.enabled(policy, now):
                    wire.fail(422, "capability_unavailable", "Native GPU admission is disabled.")
            else:
                self.check_admission(policy)
            waiting = self.db.execute("SELECT count(*) FROM commands WHERE state='accepted'").fetchone()[0]
            if waiting >= COMMAND_LIMIT:
                wire.fail(429, "queue_full", "The preflight queue is full.", retry=15)
            state = "accepted"
        elif operation in ("submit_experiment", "run_analysis"):
            budget = None
            details = None
            if operation == "submit_experiment":
                plan_id = body["plan_id"]
                plan_row = self.row("plans", owner, plan_id)
                plan = json.loads(plan_row["payload"])
                if now >= plan_row["expires"]:
                    wire.fail(410, "plan_expired", "The frozen plan expired.")
                if body["plan_sha256"] != plan["plan_sha256"] or plan["source_revision"] != self.revision:
                    wire.fail(409, "plan_mismatch", "The frozen plan or installed source identity differs.")
                if self.db.execute("SELECT 1 FROM jobs WHERE plan_id=?", (plan_id,)).fetchone():
                    wire.fail(409, "already_admitted", "The frozen plan already has a job.")
                budget = dict(plan["proposal"]["budget"], max_cpu_seconds=0)
            else:
                input_job = self.row("jobs", owner, body["input_job_id"])
                snapshot = self.snapshot(input_job, body["snapshot_id"])
                if snapshot["audit_state"] != "verified_complete" or snapshot["snapshot_sha256"] != body["snapshot_sha256"]:
                    wire.fail(409, "snapshot_mismatch", "A matching verified complete snapshot is required.")
                budget = dict(body["budget"], max_gpu_seconds=0, max_logical_world_ticks=0)
                details = body
                plan = None
            if plan is not None and plan["proposal"]["template"] == panel.REAL:
                native.reserve(self, owner, policy, body["grant_id"], budget, now)
                job = self.add_job(owner, body["grant_id"], plan, details, budget, now)
                # Native admission has its own owner-approved cumulative limits.
                grant = None
            else:
                self.check_admission(policy)
                grant = grant_for(policy, owner, body["grant_id"], now)
            if operation == "submit_experiment" and grant is not None:
                if plan["proposal"]["template"] not in grant.get("templates", [panel.FIXTURE]):
                    wire.fail(403, "grant_template", "The owner grant excludes this template.")
            elif grant is not None and panel.FIXTURE not in grant.get("templates", [panel.FIXTURE]):
                wire.fail(403, "grant_template", "This grant requires a native execution route.")
            if grant is not None:
                self.reserve(owner, policy, body["grant_id"], budget, now)
                job = self.add_job(owner, body["grant_id"], plan, details, budget, now)
        elif operation == "renew_summary_artifact":
            self.renew_summary(owner, policy, target, body["artifact_sha256"], now)
        elif operation == "control_job":
            job = self.control(owner, policy, target, body, now)
            plan_id = job["plan_id"]

        receipt = dict(command_id=command, request_id=request_id, job_id=job["id"] if job else None,
                       plan_id=plan_id, accepted_at=panel.utc(now), state=state,
                       job_revision=job["revision"] if job else None, status_path=f"/commands/{command}")
        self.db.execute("""INSERT INTO commands(id,owner,op,request_id,digest,body,receipt,state,updated,plan_id)
                           VALUES(?,?,?,?,?,?,?,?,?,?)""",
                        (command, owner, operation, request_id, digest, wire.encode(body),
                         wire.encode(receipt), state, now, plan_id))
        self.event(owner, "accepted", now, job=job, command=command)
        return receipt

    def check_admission(self, policy):
        if not policy["fixtures_enabled"] or not policy["admission_enabled"] or policy["emergency_stop"]:
            wire.fail(503, "admission_closed", "Synthetic admission is closed.", retry=15)

    def reserve(self, owner, policy, grant_id, budget, now):
        grant = grant_for(policy, owner, grant_id, now)
        queue = self.db.execute("SELECT count(*) FROM jobs WHERE grant_id IS NOT NULL AND state IN ('queued','running','held','paused')").fetchone()[0]
        if queue >= COMMAND_LIMIT:
            wire.fail(429, "queue_full", "The job queue is full.", retry=15)
        self.check_grant_budget(grant_id, grant, additional=budget)

    def check_grant_budget(self, grant_id, grant, additional=None):
        rows = self.db.execute("SELECT budget FROM jobs WHERE grant_id=?", (grant_id,)).fetchall()
        reservations = [json.loads(row["budget"]) for row in rows]
        if additional is not None:
            reservations.append(additional)
        if len(reservations) > grant["max_jobs"] or any(
                sum(b[k] for b in reservations) > grant["budgets"][k] for k in BUDGETS):
            wire.fail(429, "grant_budget", "The cumulative grant budget is exhausted.", retry=60)

    def add_job(self, owner, grant_id, plan, analysis, budget, now, *, job_id=None):
        stamp = panel.utc(now)
        expires = now + budget["max_elapsed_seconds"]
        progress = dict(assigned_rows=plan["estimate"]["assigned_rows"] if plan else None,
                        committed_rows=0, in_flight_rows=0, committed_batches=0,
                        logical_world_ticks=0, physical_world_ticks=0, attempted_gpu_seconds=0,
                        elapsed_seconds=0, active_batch_seconds=0, failed_attempts=0,
                        charged_gpu_seconds=0, disk_bytes=None, eta_seconds=None, eta_method=None)
        job = dict(id=job_id or identity("job"), kind="simulation" if plan else "analysis",
                   template_or_analysis=plan["proposal"]["template"] if plan else analysis["analysis_id"], state="queued",
                   revision=0, generation=0, created_at=stamp, updated_at=stamp, heartbeat_at=None,
                   native_status_at=None, plan_id=plan["id"] if plan else None,
                   plan_sha256=plan["plan_sha256"] if plan else None, source_revision=self.revision,
                   engine_sha256=plan["engine_sha256"] if plan else None,
                   deadline_at=panel.utc(expires), audit_state="not_started",
                   verified_receipt_sha256=None, progress=progress, holds=[], latest_snapshot_id=None,
                   terminal_reason=None)
        self.db.execute("""INSERT INTO jobs(id,owner,plan_id,grant_id,state,budget,payload,analysis,deadline)
                           VALUES(?,?,?,?,?,?,?,?,?)""",
                        (job["id"], owner, job["plan_id"], grant_id, job["state"], wire.encode(budget),
                         wire.encode(job), wire.encode(analysis) if analysis else None, expires))
        return job

    def save_job(self, row, job, now, kind="state_changed"):
        # Progress has its own committed event and snapshot identities. Keeping
        # the control revision stable lets a pause race safely with more rows.
        job["updated_at"] = panel.utc(now)
        if kind != "progress":
            job["revision"] += 1
        self.db.execute("UPDATE jobs SET state=?,payload=? WHERE id=?",
                        (job["state"], wire.encode(job), row["id"]))
        self.event(row["owner"], kind, now, job=job)

    def control(self, owner, policy, identifier, body, now):
        row = self.row("jobs", owner, identifier)
        job = json.loads(row["payload"])
        if row["grant_id"] is None:
            wire.fail(409, "read_only_job", "Imported observations are read-only.")
        is_native = job["template_or_analysis"] == panel.REAL
        (native.approved(policy, owner, row["grant_id"], now) if is_native
         else grant_for(policy, owner, row["grant_id"], now))
        state, action = job["state"], body["action"]
        if body["expected_revision"] != job["revision"]:
            wire.fail(409, "stale_revision", "Read the current job before sending control.", revision=job["revision"])
        if is_native and action == "resume":
            wire.fail(409, "native_recovery_required", "This native prefix requires verified local reconciliation.")
        if action == "pause" and state in ACTIVE:
            job.update(state="paused", holds=[])
        elif action == "resume" and state in {"paused", "held", "interrupted"}:
            self.check_admission(policy)
            grant_for(policy, owner, row["grant_id"], now)
            if now >= row["deadline"]:
                wire.fail(409, "deadline_expired", "The job deadline expired.")
            job.update(state="queued", holds=[])
        elif action == "cancel" and state not in TERMINAL:
            job.update(state="cancelled", holds=[], terminal_reason="cancelled_by_researcher")
        else:
            wire.fail(409, "invalid_transition", "The action is unavailable in the current state.")
        if not is_native and job["state"] in {"paused", "cancelled"} and job["progress"]["committed_rows"]:
            self.partial_snapshot(row, job, now)
        else:
            self.save_job(row, job, now)
        return job

    def event(self, owner, kind, now, *, job=None, command=None):
        payload = dict(id=identity("event"), job_id=job["id"] if job else None, command_id=command,
                       generation=job["generation"] if job else None, kind=kind, occurred_at=panel.utc(now),
                       state=job["state"] if job else None, reason_code=job["terminal_reason"] if job else None,
                       snapshot_id=job["latest_snapshot_id"] if job else None,
                       job_revision=job["revision"] if job else None)
        self.db.execute("INSERT INTO events(owner,job_id,payload) VALUES(?,?,?)",
                        (owner, payload["job_id"], wire.encode(payload)))

    def tick(self):
        """One bounded local scheduling pass. HTTP handlers only enqueue work."""
        with self.transaction():
            now = self.clock()
            policy = grants.active_policy(self.db, self.policy.load(), now)
            self.db.execute("UPDATE artifacts SET data=x'' WHERE expires<=? AND length(data)>0", (now,))
            self.db.execute("""INSERT INTO metadata VALUES('heartbeat',?)
                               ON CONFLICT(key) DO UPDATE SET value=excluded.value""", (str(now),))
            waiting = self.db.execute("SELECT * FROM commands WHERE state='accepted' ORDER BY seq LIMIT 1").fetchone()
            if waiting:
                self.freeze(waiting, policy, now)
            row = self.db.execute("""SELECT * FROM jobs WHERE grant_id IS NOT NULL AND state IN ('held','paused') AND deadline<=?
                                     AND json_extract(payload,'$.template_or_analysis') != 'duet.vector4.panel.v1'
                                     ORDER BY deadline LIMIT 1""", (now,)).fetchone()
            if row:
                self.expire(row, json.loads(row["payload"]), now)
            row = self.db.execute("""SELECT * FROM jobs WHERE grant_id IS NOT NULL AND state IN ('queued','running')
                                     AND json_extract(payload,'$.template_or_analysis') != 'duet.vector4.panel.v1'
                                     ORDER BY state='running' DESC, seq LIMIT 1""").fetchone()
            if row:
                self.advance(row, policy, now)

    def freeze(self, command, policy, now):
        body = json.loads(command["body"])
        proposal = body["proposal"]
        owner = command["owner"]
        plan_id = identity("plan")
        allocated = self.db.execute("SELECT value FROM metadata WHERE key='fixture_counter'").fetchone()
        first = int(allocated["value"]) if allocated else 0
        try:
            if proposal["template"] == panel.FIXTURE:
                self.check_admission(policy)
            elif not native.enabled(policy, now):
                wire.fail(503, "native_disabled", "Native GPU admission is disabled.")
            if (proposal["parent_job_id"] is None) != (proposal["parent_snapshot_id"] is None):
                wire.fail(422, "incomplete_parent", "A parent binds both job and snapshot IDs.")
            if proposal["design_role"] == "replication" and proposal["parent_job_id"] is None:
                wire.fail(422, "missing_parent", "Replication requires a verified parent snapshot.")
            if proposal["parent_job_id"]:
                prior = self.row("jobs", owner, proposal["parent_job_id"])
                snapshot = self.snapshot(prior, proposal["parent_snapshot_id"])
                if snapshot["audit_state"] != "verified_complete":
                    wire.fail(409, "parent_unverified", "The parent must be verified complete.")
            if proposal["template"] == panel.REAL:
                plan, native_bytes = native.compile_plan(proposal, plan_id, now, self.revision)
                next_seed = first
            else:
                plan, native_bytes, next_seed = panel.compile_fixture(proposal, first, plan_id, now, self.revision)
        except wire.Error as error:
            self.db.execute("UPDATE commands SET state='rejected',error=?,updated=? WHERE id=?",
                            (wire.encode(error.body(body["request_id"])), now, command["id"]))
        else:
            self.db.execute("INSERT INTO plans VALUES(?,?,?,?,?)",
                            (plan_id, owner, now + 600, wire.encode(plan), native_bytes))
            self.db.execute("""INSERT INTO metadata VALUES('fixture_counter',?)
                               ON CONFLICT(key) DO UPDATE SET value=excluded.value""", (str(next_seed),))
            self.db.execute("UPDATE commands SET state='applied',plan_id=?,updated=? WHERE id=?",
                            (plan_id, now, command["id"]))
        self.event(owner, "settlement", now, command=command["id"])

    def expire(self, row, job, now):
        job.update(state="failed", terminal_reason="deadline_expired", holds=[])
        if row["plan_id"] and job["progress"]["committed_rows"]:
            self.partial_snapshot(row, job, now)
        else:
            self.save_job(row, job, now)

    def advance(self, row, policy, now):
        job = json.loads(row["payload"])
        if now >= row["deadline"]:
            self.expire(row, job, now)
            return
        try:
            current_grant = grant_for(policy, row["owner"], row["grant_id"], now)
            self.check_grant_budget(row["grant_id"], current_grant)
            if (policy["emergency_stop"] or not policy["fixtures_enabled"]
                    or (job["state"] == "queued" and not policy["admission_enabled"])):
                wire.fail(503, "operator_hold", "Owner policy closed this dispatch boundary.")
        except wire.Error as error:
            job.update(state="held", holds=[hold(error.code, str(error))])
            self.save_job(row, job, now, "hold")
            return
        if job["source_revision"] != self.revision:
            self.quarantine(row, job, now, "source_changed")
            return
        if job["state"] == "queued":
            job.update(state="running", generation=job["generation"] + 1, holds=[], heartbeat_at=panel.utc(now))
            self.save_job(row, job, now)
            return
        job["heartbeat_at"] = panel.utc(now)
        job["progress"]["elapsed_seconds"] = max(0, int(now - deadline(job["created_at"])))
        if row["analysis"]:
            self.run_analysis(row, job, now)
            return
        plan = self.row("plans", row["owner"], row["plan_id"])
        frozen = json.loads(plan["payload"])
        native = plan["native"]
        if not self.plan_valid(frozen, native):
            self.quarantine(row, job, now, "plan_integrity")
            return
        try:
            rows, digests = self.verified_prefix(row, native)
        except ValueError:
            self.quarantine(row, job, now, "batch_integrity")
            return
        start = len(rows)
        if start != job["progress"]["committed_rows"]:
            self.quarantine(row, job, now, "progress_integrity")
            return
        width = frozen["proposal"]["parameters"]["max_batch_width"]
        batch = panel.rows_for(native, start, start + width)
        data = wire.encode(batch)
        digest = wire.sha(data)
        self.db.execute("INSERT INTO batches VALUES(?,?,?,?,?)",
                        (row["id"], start, job["generation"], data, digest))
        rows.extend(batch)
        digests.append(digest)
        progress = job["progress"]
        total = progress["assigned_rows"]
        ticks = sum(r[2] for r in rows)
        progress.update(committed_rows=len(rows), committed_batches=len(digests),
                        logical_world_ticks=ticks, physical_world_ticks=ticks)
        if len(rows) == total:
            self.publish_panel(row, job, frozen, rows, digests, now, complete=True)
        else:
            self.publish_panel(row, job, frozen, rows, digests, now, complete=False, provisional=True)

    @staticmethod
    def plan_valid(plan, native):
        body = {key: value for key, value in plan.items() if key != "plan_sha256"}
        return plan["native_plan_sha256"] == wire.sha(native) and plan["plan_sha256"] == wire.sha(wire.encode(body))

    def verified_prefix(self, row, native):
        rows, digests = [], []
        for batch in self.db.execute("SELECT * FROM batches WHERE job_id=? ORDER BY start", (row["id"],)):
            data = batch["rows"]
            items = json.loads(data)
            expected = panel.rows_for(native, len(rows), len(rows) + len(items))
            if (batch["start"] != len(rows) or not items or wire.sha(data) != batch["digest"]
                    or wire.encode(expected) != data):
                raise ValueError("Invalid fixture prefix")
            rows.extend(items)
            digests.append(batch["digest"])
        return rows, digests

    def quarantine(self, row, job, now, reason):
        job.update(state="quarantined", audit_state="failed", terminal_reason=reason, latest_snapshot_id=None)
        self.save_job(row, job, now, "audit")

    def partial_snapshot(self, row, job, now):
        if not row["plan_id"] or not job["progress"]["committed_rows"]:
            return
        plan = self.row("plans", row["owner"], row["plan_id"])
        frozen = json.loads(plan["payload"])
        try:
            if not self.plan_valid(frozen, plan["native"]):
                raise ValueError("Invalid fixture plan")
            rows, digests = self.verified_prefix(row, plan["native"])
        except ValueError:
            self.quarantine(row, job, now, "batch_integrity")
        else:
            self.publish_panel(row, job, frozen, rows, digests, now, complete=False)

    def publish_panel(self, row, job, plan, rows, digests, now, *, complete, provisional=False):
        receipt = wire.sha(wire.encode([plan["plan_sha256"], digests]))
        fields = panel.summary_values(plan["proposal"], rows)
        fields.update(assigned_rows=job["progress"]["assigned_rows"], committed_rows=len(rows))
        self.publish(row, job, now, fields, receipt,
                     ["Synthetic fixture outcomes. Do not interpret as scientific evidence."],
                     complete=complete, provisional=provisional)

    def run_analysis(self, row, job, now):
        request = json.loads(row["analysis"])
        try:
            source = self.row("jobs", row["owner"], request["input_job_id"])
            snapshot = self.snapshot(source, request["snapshot_id"])
            if snapshot["snapshot_sha256"] != request["snapshot_sha256"]:
                raise ValueError("Changed analysis input")
        except (wire.Error, ValueError):
            self.quarantine(row, job, now, "analysis_input_integrity")
            return
        fields = {k: snapshot[k] for k in ("assigned_rows", "committed_rows", "independent_founders",
                  "observed_founders", "early_extinctions", "missing_rows", "arms", "contrasts",
                  "controls", "contradictions")}
        artifact = None
        if request["analysis_id"] == panel.TICKS:
            progress = json.loads(source["payload"])["progress"]
            artifact = wire.encode({"analysis_id": panel.TICKS, "input_snapshot_sha256": snapshot["snapshot_sha256"],
                                    "progress": progress,
                                    "fixture": json.loads(source["payload"])["template_or_analysis"] == panel.FIXTURE})
        receipt = wire.sha(wire.encode([snapshot["snapshot_sha256"], request["analysis_id"], panel.ANALYSIS]))
        self.publish(row, job, now, fields, receipt, snapshot["limitations"],
                     complete=True, artifact=artifact)

    def publish(self, row, job, now, fields, receipt, limitations, *, complete, artifact=None, provisional=False, reported=False, analysis_sha256=panel.ANALYSIS):
        snapshot_id = identity("snapshot")
        artifact_id = None if provisional else identity("artifact")
        audit_state = "reported_complete" if reported else (
            "provisional" if provisional else "verified_complete" if complete else "verified_partial"
        )
        snapshot = dict(snapshot_id=snapshot_id, job_id=job["id"], plan_sha256=job["plan_sha256"],
                        source_revision=job["source_revision"], native_receipt_sha256=receipt,
                        analysis_sha256=analysis_sha256, observed_at=panel.utc(now),
                        audit_state=audit_state, limitations=limitations,
                        artifact_ids=[artifact_id] if artifact_id else [], truncated=False, **fields)
        snapshot["snapshot_sha256"] = wire.sha(wire.encode(snapshot))
        payload = wire.encode(snapshot)
        data = artifact if artifact is not None else payload
        used = self.db.execute("SELECT coalesce(sum(length(data)),0) FROM artifacts WHERE job_id=?",
                               (row["id"],)).fetchone()[0]
        if (len(payload) > wire.SUMMARY_BYTES
                or (artifact_id and used + len(data) > json.loads(row["budget"])["max_artifact_bytes"])):
            self.quarantine(row, job, now, "projection_budget")
            return
        self.db.execute("INSERT INTO snapshots VALUES(?,?,?)", (snapshot_id, row["id"], payload))
        previous = job["latest_snapshot_id"]
        self.db.execute("""DELETE FROM snapshots WHERE id=? AND job_id=?
                           AND NOT EXISTS (SELECT 1 FROM artifacts WHERE snapshot_id=?)""",
                        (previous, row["id"], previous))
        if artifact_id:
            expires = now + 86400
            meta = dict(id=artifact_id, job_id=job["id"], snapshot_id=snapshot_id,
                        media_type="application/json", kind="analysis" if artifact else "summary",
                        size_bytes=len(data), sha256=wire.sha(data), source_receipt_sha256=receipt,
                        export_class="research_summary", expires_at=panel.utc(expires), chunk_max_bytes=wire.CHUNK_BYTES)
            self.db.execute("""INSERT INTO artifacts(id,job_id,snapshot_id,expires,payload,data)
                               VALUES(?,?,?,?,?,?)""",
                            (artifact_id, row["id"], snapshot_id, expires, wire.encode(meta), data))
            if not reported:
                job["verified_receipt_sha256"] = receipt
        job.update(audit_state=audit_state, latest_snapshot_id=snapshot_id)
        if complete:
            job["state"] = "completed"
        self.save_job(row, job, now, "progress" if provisional else "snapshot")

    @staticmethod
    def check_report_approval(job, policy):
        payload = json.loads(job["payload"])
        observation = payload.get("native_observation", {})
        digest = observation.get("report_sha256")
        if (job["grant_id"] and payload["template_or_analysis"] == panel.REAL
                and not policy.get("native_grants", {}).get(job["grant_id"], {})
                .get("native_limits", {}).get("summary_export")):
            wire.fail(404, "not_found", "Resource unavailable.")
        if digest and digest not in policy.get("approved_report_sha256", ()):
            wire.fail(404, "not_found", "Resource unavailable.")

    def snapshot(self, job, snapshot_id):
        if snapshot_id is None:
            snapshot_id = json.loads(job["payload"])["latest_snapshot_id"]
        row = owned(self.db.execute("SELECT payload FROM snapshots WHERE id=? AND job_id=?",
                                    (snapshot_id, job["id"])).fetchone())
        obj = json.loads(row["payload"])
        body = {key: value for key, value in obj.items() if key != "snapshot_sha256"}
        if wire.sha(wire.encode(body)) != obj["snapshot_sha256"]:
            wire.fail(503, "snapshot_integrity", "Snapshot verification failed.")
        return obj

    def read(self, owner, policy, operation, identifier, query, now):
        if operation == "research_status":
            return self.status(owner, policy, now)
        if operation == "list_capabilities":
            return self.capabilities(policy, now)
        if operation == "research_resume":
            return self.resume(owner, policy, now)
        if operation == "get_grant_request":
            row = grants.find(self.db, identifier, owner)
            result = grants.public_request(row, now)
            if result["status"] == "approved" and result["id"] not in policy["native_grants"]:
                result.update(status="revoked", grant_id=None)
            return result
        if operation == "get_command":
            row = self.row("commands", owner, identifier)
            body = json.loads(row["body"])
            if "grant_id" in body:
                grant_for(policy, owner, body["grant_id"], now)
            return dict(receipt=json.loads(row["receipt"]), current_state=row["state"],
                        updated_at=panel.utc(row["updated"]), error=json.loads(row["error"]) if row["error"] else None,
                        plan_id=row["plan_id"])
        if operation == "get_plan":
            row = self.row("plans", owner, identifier)
            plan = json.loads(row["payload"])
            if not self.plan_valid(plan, row["native"]):
                wire.fail(503, "plan_integrity", "Frozen plan verification failed.")
            used = self.db.execute("SELECT 1 FROM jobs WHERE plan_id=?", (identifier,)).fetchone()
            state = "admitted" if used else "expired" if now >= row["expires"] else "ready"
            return dict(plan, state=state, holds=[])
        if operation in ("get_job", "get_summary", "list_artifacts"):
            row = self.visible_job(owner, policy, identifier)
            if operation == "get_job":
                return job_document(row)
            self.check_report_approval(row, policy)
            snapshot = self.snapshot(row, query.get("snapshot_id"))
            if operation == "get_summary":
                return snapshot
            if row["grant_id"]:
                grant_for(policy, row["owner"], row["grant_id"], now)
            return self.page(owner, operation, identifier, query, now)
        if operation in ("list_jobs", "poll_events"):
            visible_owner = owner
            if query.get("job_id"):
                visible_owner = self.visible_job(owner, policy, query["job_id"])["owner"]
            return self.page(owner, operation, identifier, query, now, visible_owner=visible_owner,
                             delegated=policy.get("read_access", {}).get(owner, ()))
        if operation in ("get_artifact", "read_artifact_chunk"):
            return self.artifact(owner, policy, operation, identifier, query, now)
        raise ValueError("unimplemented registered operation")

    def status(self, owner, policy, now):
        row = self.db.execute("SELECT value FROM metadata WHERE key='heartbeat'").fetchone()
        last = float(row["value"]) if row else None
        enabled = policy["fixtures_enabled"] and policy["admission_enabled"] and not policy["emergency_stop"]
        native_enabled = native.enabled(policy, now)
        resources = dict(gpu_available=False, gpu_lease_state="unknown" if native_enabled else "disabled",
                         gpu_utilization_pct=None, gpu_temperature_c=None, vram_free_bytes=None,
                         disk_available_bytes=None, disk_reserve_bytes=None, gpu_seconds_remaining=None,
                         admission_enabled=enabled, fixture_admission_enabled=enabled,
                         native_admission_enabled=native_enabled,
                         holds=[] if native_enabled else [hold("native_disabled", "Native GPU admission is disabled.")])
        if self.native_worker is not None and self.native_worker.is_alive():
            resources["gpu_lease_state"] = "owned"
        if self.monitoring:
            if resources["gpu_lease_state"] != "owned":
                if self.monitoring["processes"]:
                    resources["holds"].append(hold("local_gpu_in_use", "Local GPU work is visible to the Resource Manager."))
                    if native_enabled:
                        resources["gpu_lease_state"] = "busy"
                elif native_enabled and self.monitoring["process_query_complete"]:
                    resources["gpu_lease_state"] = "free"
            devices = self.monitoring["devices"]
            resources["gpu_available"] = self.monitoring["available"]
            if devices:
                resources["gpu_utilization_pct"] = int(devices[0]["utilization_percent"]) if devices[0]["utilization_percent"] is not None else None
                resources["gpu_temperature_c"] = int(devices[0]["temperature_c"]) if devices[0]["temperature_c"] is not None else None
                resources["vram_free_bytes"] = devices[0]["vram_free_bytes"]
        counts = dict(self.db.execute("SELECT state,count(*) FROM jobs WHERE owner=? GROUP BY state", (owner,)))
        return dict(schema_version="1", server_time=panel.utc(now),
                    host_observed_at=panel.utc(last) if last is not None else None,
                    host_state="online" if last is not None and 0 <= now-last < 15 else "stale",
                    registry_revision=panel.REGISTRY, active_jobs=counts.get("running", 0),
                    queued_jobs=counts.get("queued", 0), resources=resources, poll_after_seconds=15,
                    monitoring=self.monitoring)

    def capabilities(self, policy, now):
        available = policy["fixtures_enabled"]
        base = dict(engine_sha256=None, source_revision=self.revision, enabled=False,
                    reason="Native admission is closed by the local commissioning policy.", execution_kind="gpu",
                    parameter_schema_id="PanelParameters", analysis_ids=[panel.SURVIVAL, panel.TICKS],
                    rehearsal_required=True, rehearsal_state="required", control_actions=[],
                    resume_unit="batch", checkpoint_branching=False)
        fixture = dict(base, template=panel.FIXTURE, enabled=available, engine_sha256=panel.ENGINE,
                       reason="Synthetic only, up to 512 assigned rows" if available else "Fixtures disabled by owner policy.",
                       execution_kind="cpu", rehearsal_required=False, rehearsal_state="not_required",
                       control_actions=["pause", "resume", "cancel"] if available else [])
        return dict(schema_version="1", registry_revision=panel.REGISTRY, observed_at=panel.utc(now),
                    max_request_bytes=wire.REQUEST_BYTES, max_response_bytes=wire.RESPONSE_BYTES,
                    max_page_size=100, max_chunk_bytes=wire.CHUNK_BYTES,
                    templates=[dict(base, template=panel.REAL, enabled=native.enabled(policy, now),
                        engine_sha256=native.engine(),
                        reason="Exploratory public rehearsal cohort, at most 38 founders, S2400 and 128-wide batches."
                               if native.enabled(policy, now) else base["reason"],
                        control_actions=["pause","cancel"] if native.enabled(policy, now) else [],
                        rehearsal_state="passed" if native.enabled(policy, now) else "required"), fixture], analysis_ids=[panel.SURVIVAL, panel.TICKS])

    def page(self, owner, route, identifier, query, now, *, visible_owner=None, delegated=()):
        filters = wire.encode([identifier, sorted(delegated), {k: v for k, v in query.items()
                                                                 if k not in {"cursor", "limit"}}])
        table = {"list_jobs": "jobs", "poll_events": "events", "list_artifacts": "artifacts"}[route]
        clauses, args = [], []
        if table == "artifacts":
            clauses.extend(("job_id=?", "snapshot_id=?", "expires>?"))
            args.extend((identifier, query["snapshot_id"], now))
        else:
            if table == "jobs" and delegated:
                slots = ",".join("?" for _ in delegated)
                clauses.append(f"(owner=? OR id IN ({slots}))")
                args.extend((owner, *delegated))
            else:
                clauses.append("owner=?")
                args.append(visible_owner or owner)
            if query.get("job_id"):
                clauses.append("job_id=?")
                args.append(query["job_id"])
            if query.get("state"):
                clauses.append("state=?")
                args.append(query["state"])
        where = " AND ".join(clauses)
        lower = 0
        upper = self.db.execute(f"SELECT coalesce(max(seq),0) FROM {table} WHERE {where}", args).fetchone()[0]
        cursor = query.get("cursor")
        if cursor:
            previous = self.db.execute("SELECT * FROM cursors WHERE id=? AND owner=?", (cursor, owner)).fetchone()
            if previous is None or previous["expires"] <= now:
                wire.fail(410, "cursor_expired", "Restart from a fresh page or current snapshot.")
            if previous["route"] != route or previous["filters"] != filters:
                wire.fail(409, "cursor_scope", "The cursor belongs to different filters.")
            lower, upper = previous["position"], previous["watermark"]
            if route == "poll_events" and lower == upper:
                upper = max(upper, self.db.execute(
                    f"SELECT coalesce(max(seq),0) FROM {table} WHERE {where}", args).fetchone()[0])
        limit = query.get("limit", 25)
        rows = self.db.execute(f"""SELECT seq,payload FROM {table} WHERE {where}
                                  AND seq>? AND seq<=? ORDER BY seq LIMIT ?""",
                               (*args, lower, upper, limit + 1)).fetchall()
        more = len(rows) > limit
        selected = rows[:limit]
        token = None
        if more or route == "poll_events":
            position = selected[-1]["seq"] if more else upper
            if cursor and (position, upper) == (previous["position"], previous["watermark"]):
                token = cursor
            else:
                token = identity("cursor")
                self.db.execute("DELETE FROM cursors WHERE expires<=?", (now,))
                self.db.execute("INSERT INTO cursors VALUES(?,?,?,?,?,?,?)",
                                (token, owner, route, filters, position, upper, now + PAGE_TTL))
        # The numeric sequence is private. The watermark is a stable scoped label.
        mark = wire.sha(wire.encode([owner, route, filters.hex(), upper]))
        read_item = job_document if table == "jobs" else lambda row: json.loads(row["payload"])
        return dict(items=[read_item(row) for row in selected],
                    page=dict(next_cursor=token, has_more=more, watermark=mark))

    def resume(self, owner, policy, now):
        rows = self.db.execute("""SELECT * FROM jobs WHERE owner=?
                                  ORDER BY state IN ('running','queued','held','paused') DESC, seq DESC LIMIT 10""",
                               (owner,)).fetchall()
        recent = []
        for row in rows:
            job = json.loads(row["payload"])
            summary = None
            if job["latest_snapshot_id"]:
                try:
                    self.check_report_approval(row, policy)
                    snapshot = self.snapshot(row, job["latest_snapshot_id"])
                    summary = {k: snapshot[k] for k in ("snapshot_id", "snapshot_sha256", "assigned_rows",
                               "committed_rows", "audit_state")}
                except wire.Error:
                    pass
            recent.append(dict(id=job["id"], state=job["state"], audit_state=job["audit_state"],
                               template=job["template_or_analysis"], revision=job["revision"],
                               current_summary=summary, holds=job["holds"]))
        quotas = []
        for grant_id, grant in policy["grants"].items():
            if grant["principal"] != owner or now >= deadline(grant["expires_at"]):
                continue
            reserved = [json.loads(row[0]) for row in self.db.execute(
                "SELECT budget FROM jobs WHERE grant_id=?", (grant_id,))]
            quotas.append(dict(id=grant_id, expires_at=grant["expires_at"],
                               jobs_remaining=max(0, grant["max_jobs"]-len(reserved)),
                               remaining={k: max(0, grant["budgets"][k]-sum(b[k] for b in reserved)) for k in BUDGETS}))
        native_quotas = []
        for grant_id, rule in policy.get("native_grants", {}).items():
            if rule["principal"] != owner or now >= deadline(rule["expires_at"]):
                continue
            remaining = native.grant_remaining(self.db, policy, grant_id)
            native_quotas.append(dict(id=grant_id, expires_at=rule["expires_at"],
                attempts_remaining=remaining["attempts"],
                remaining_gpu_seconds=remaining["max_gpu_seconds"],
                remaining_wall_seconds=remaining["max_elapsed_seconds"],
                remaining_storage_bytes=remaining["max_artifact_bytes"],
                limits=rule["native_limits"], pool_id=rule.get("pool_id")))
        status = self.status(owner, policy, now)
        return dict(observed_at=panel.utc(now), host_state=status["host_state"],
                    fixture_admission_enabled=status["resources"]["fixture_admission_enabled"],
                    native_admission_enabled=native.enabled(policy, now), holds=status["resources"]["holds"],
                    recent_jobs=recent, grants=quotas[:16], native_grants=native_quotas[:16])

    def artifact_authority(self, owner, policy, identifier, now):
        row = owned(self.db.execute("SELECT * FROM artifacts WHERE id=?", (identifier,)).fetchone())
        job = self.visible_job(owner, policy, row["job_id"])
        self.check_report_approval(job, policy)
        if job["grant_id"]:
            grant_for(policy, job["owner"], job["grant_id"], now)
        return row, job

    def renew_summary(self, owner, policy, identifier, digest, now):
        row, job = self.artifact_authority(owner, policy, identifier, now)
        meta = json.loads(row["payload"])
        if meta["kind"] != "summary" or digest != meta["sha256"]:
            wire.fail(409, "artifact_identity", "Only the exact retained summary may be renewed.")
        data = wire.encode(self.snapshot(job, row["snapshot_id"]))
        if len(data) != meta["size_bytes"] or wire.sha(data) != digest:
            wire.fail(503, "artifact_integrity", "Retained summary verification failed.")
        expires = now + 86400
        meta["expires_at"] = panel.utc(expires)
        self.db.execute("UPDATE artifacts SET expires=?,payload=?,data=? WHERE id=?",
                        (expires, wire.encode(meta), data, identifier))

    def artifact(self, owner, policy, operation, identifier, query, now):
        row, _ = self.artifact_authority(owner, policy, identifier, now)
        if now >= row["expires"]:
            wire.fail(410, "artifact_expired", "The artifact grant expired.")
        meta = json.loads(row["payload"])
        if operation == "get_artifact":
            return meta
        offset, length = query["offset"], query["length"]
        data = row["data"]
        if len(data) != meta["size_bytes"] or wire.sha(data) != meta["sha256"]:
            wire.fail(503, "artifact_integrity", "Artifact verification failed.")
        if offset > len(data):
            wire.fail(422, "invalid_range", "The offset exceeds the artifact size.")
        chunk = data[offset:offset+length]
        end = offset + len(chunk)
        return dict(artifact_id=identifier, artifact_sha256=meta["sha256"], total_bytes=len(data),
                    offset=offset, bytes=len(chunk), chunk_sha256=wire.sha(chunk),
                    data_base64=base64.b64encode(chunk).decode("ascii"),
                    next_offset=end if end < len(data) else None)

    def consume_nonce(self, nonce, now):
        with self.transaction():
            self.db.execute("DELETE FROM relay_nonces WHERE expires<=?", (now,))
            return bool(self.db.execute("INSERT OR IGNORE INTO relay_nonces VALUES(?,?)",
                                        (nonce, now + 61)).rowcount)

    def observation_job(self, owner, identifier, now):
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone()
        if row is not None:
            if row["owner"] != owner or row["grant_id"] is not None:
                return None, None
            return row, json.loads(row["payload"])
        budget = dict.fromkeys(BUDGETS, 0)
        budget.update(max_elapsed_seconds=1, max_artifact_bytes=wire.SUMMARY_BYTES)
        job = self.add_job(owner, None, None, {"analysis_id": panel.REAL}, budget, now,
                           job_id=identifier)
        quiet = dict.fromkeys(job["progress"])
        quiet["failed_attempts"] = 0
        job.update(kind="simulation", state="unknown", source_revision=None, deadline_at=None,
                   audit_state="unavailable", progress=quiet, native_observation={})
        self.db.execute("INSERT INTO observed_campaigns VALUES(?,?,NULL)", (identifier, now))
        return self.row("jobs", owner, identifier), job

    def known_campaigns(self, owner):
        with self.mutex:
            return self.db.execute("""
                SELECT r.job_id, r.folder, r.manifest_sha256
                FROM observed_roots r JOIN jobs j ON j.id=r.job_id
                JOIN observed_campaigns o ON o.job_id=r.job_id
                WHERE j.owner=? AND o.report_sha256 IS NULL AND j.state IN ('running','unknown','paused')
                ORDER BY o.last_seen DESC LIMIT 128
            """, (owner,)).fetchall()

    def reconcile_monitor(self, policy, data, identities, reports, stopped=()):
        """Keep host sampling outside the transaction and changes atomic inside it."""
        owner = policy.get("monitor_owner")
        with self.transaction():
            self.monitoring = data
            if not owner:
                return
            now = self.clock()
            for report in reports:
                self.reconcile_report(owner, policy, report, now)
            for observation, manifest in stopped:
                self.reconcile_progress(owner, observation, manifest, now, after_exit=True)
            if data is not None and data["process_query_complete"] and not data["processes_truncated"]:
                for observation in data["campaigns"]:
                    self.reconcile_progress(owner, observation, identities.get(observation["id"], {}), now)
                missing = self.db.execute("""
                    SELECT j.* FROM observed_campaigns o JOIN jobs j ON j.id=o.job_id
                    WHERE j.owner=? AND o.report_sha256 IS NULL AND j.state='running' AND o.last_seen<?
                """, (owner, now - 30)).fetchall()
                for row in missing:
                    job = json.loads(row["payload"])
                    job.update(state="unknown", audit_state="unavailable",
                               terminal_reason="native_process_no_longer_observed")
                    job["progress"].update(in_flight_rows=None, eta_seconds=None, eta_method=None)
                    self.save_job(row, job, now, "interruption")

    def reconcile_progress(self, owner, observation, manifest, now, *, after_exit=False):
        identifier = observation["id"]
        row, job = self.observation_job(owner, identifier, now)
        if job is None or job.get("native_observation", {}).get("report_sha256"):
            return
        native_state = observation["state"]
        state = {"running": "running", "paused": "paused", "failed": "failed",
                 "interrupted": "interrupted"}.get(native_state, "unknown")
        last_state = job["state"]
        job.update(state=state, audit_state="provisional", terminal_reason=None,
                   native_status_at=observation["observed_at"], heartbeat_at=panel.utc(now))
        for key, pattern in (("engine_sha256", r"[a-f0-9]{64}"), ("plan_sha256", r"[a-f0-9]{64}"),
                             ("source_revision", r"[a-f0-9]{40}")):
            field = {"engine_sha256": "source", "plan_sha256": "plan_sha256", "source_revision": "commit"}[key]
            value = manifest.get(field)
            if isinstance(value, str) and re.fullmatch(pattern, value):
                job[key] = value
        progress = observation["progress"]
        estimate = progress["remaining_seconds"] if state == "running" else None
        job["progress"].update(assigned_rows=progress["total"], committed_rows=progress["completed"],
                               in_flight_rows=progress["in_flight"], committed_batches=progress["batches"],
                               logical_world_ticks=progress["logical_world_ticks"],
                               physical_world_ticks=progress["physical_world_ticks"],
                               active_batch_seconds=progress["batch_seconds"],
                               eta_seconds=math.ceil(estimate) if estimate is not None else None,
                               eta_method="native_status" if estimate is not None else None)
        job["native_observation"] = dict(provenance="native_status", report_sha256=None, remote_control=False)
        status_digest = manifest.get("_status_digest")
        if not after_exit:
            if status_digest is not None:
                self.db.execute("INSERT OR IGNORE INTO observed_roots VALUES(?,?,?)",
                                (identifier, manifest["_folder"], status_digest))
            self.db.execute("UPDATE observed_campaigns SET last_seen=? WHERE job_id=?", (now, identifier))
        prior = json.loads(row["payload"])
        if any(prior.get(key) != job.get(key) for key in ("state", "native_status_at", "progress")):
            self.save_job(row, job, now, "progress" if last_state == state else "state_changed")

    def reconcile_report(self, owner, policy, report, now):
        row, job = self.observation_job(owner, report.job_id, now)
        if job is None:
            return
        previous = job.get("native_observation", {}).get("report_sha256")
        if previous is not None and previous != report.digest:
            # Preserve the last accepted immutable report on conflicting replacement.
            return
        approved = report.digest in policy.get("approved_report_sha256", ())
        if previous == report.digest and (job["latest_snapshot_id"] or not approved):
            return
        job.update(state="completed", audit_state="reported_complete", native_status_at=report.observed_at,
                   source_revision=report.source_revision, plan_sha256=report.plan_sha256,
                   terminal_reason=None, native_observation=dict(provenance="sealed_retained_report",
                   report_sha256=report.digest, remote_control=False))
        job["progress"].update(report.progress, eta_method=None)
        self.db.execute("UPDATE observed_campaigns SET report_sha256=?,last_seen=? WHERE job_id=?",
                        (report.digest, now, report.job_id))
        if not approved:
            self.save_job(row, job, now, "audit")
            return
        from .history import ANALYSIS

        science = report.science
        fields = dict(assigned_rows=report.progress["assigned_rows"], committed_rows=report.progress["committed_rows"],
                      independent_founders=science["independent_founders"], observed_founders=science["independent_founders"],
                      early_extinctions=None, missing_rows=0, arms=[], contrasts=[], controls=[], contradictions=[],
                      retained_contrast=science)
        self.publish(row, job, now, fields, report.digest,
                     ["Producer-audited report with verified cleanup checksum. The native payload was retired.",
                      "Survival uses final activity across matched fields. Uncertainty and early losses are unavailable."],
                     complete=True, reported=True, analysis_sha256=ANALYSIS)

    def import_observation(self, owner, fields, manifest, native_audit, receipts):
        """Publish only an approved aggregate, atomically and idempotently."""
        from .policy import authorized_principal
        now = self.clock()
        receipt = wire.sha(wire.encode([native_audit["manifest"], receipts, fields]))
        with self.transaction():
            principal = authorized_principal(self.policy.load(), owner, now)
            if "read" not in principal.scopes:
                wire.fail(403, "missing_scope", "Observation principal requires read scope.")
            prior = self.db.execute("SELECT job_id FROM imports WHERE owner=? AND receipt=?",
                                    (owner, receipt)).fetchone()
            if prior:
                return json.loads(self.row("jobs", owner, prior["job_id"])["payload"])
            budget = dict.fromkeys(BUDGETS, 0)
            budget.update(max_elapsed_seconds=1, max_artifact_bytes=wire.SUMMARY_BYTES)
            job = self.add_job(owner, None, None, {"analysis_id": panel.REAL}, budget, now)
            row = self.row("jobs", owner, job["id"])
            job.update(kind="simulation", engine_sha256=manifest["source"],
                       plan_sha256=manifest["plan_sha256"], source_revision=manifest["commit"],
                       native_status_at=panel.utc(now), deadline_at=None)
            job["progress"].update(assigned_rows=fields["assigned_rows"], committed_rows=fields["committed_rows"],
                                   committed_batches=native_audit["batches"],
                                   logical_world_ticks=native_audit["logical_world_ticks"],
                                   physical_world_ticks=native_audit["physical_world_ticks"],
                                   attempted_gpu_seconds=None, charged_gpu_seconds=None, elapsed_seconds=None,
                                   active_batch_seconds=int(native_audit["batch_seconds"]))
            self.publish(row, job, now, fields, receipt,
                         ["Owner-approved stopped native run. Endpoint definitions apply to these frozen assignments."],
                         complete=True)
            self.db.execute("INSERT INTO imports VALUES(?,?,?)", (owner, receipt, job["id"]))
            return job
