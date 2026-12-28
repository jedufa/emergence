"""Researcher requests and owner-local grant decisions in the gateway ledger."""
from contextlib import closing
import json
import os
from pathlib import Path
import secrets
import sqlite3

from . import wire
from .policy import Policy, deadline

SCHEMA = """
CREATE TABLE IF NOT EXISTS native_grant_requests (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, request_id TEXT NOT NULL,
    body BLOB NOT NULL, status TEXT NOT NULL, created REAL NOT NULL, expires REAL NOT NULL,
    decided REAL, approval TEXT, pool_id TEXT,
    UNIQUE (owner, request_id)
);
CREATE INDEX IF NOT EXISTS native_grant_requests_owner
    ON native_grant_requests(owner, created);
CREATE INDEX IF NOT EXISTS native_grant_requests_pool
    ON native_grant_requests(pool_id);
CREATE INDEX IF NOT EXISTS native_grant_requests_status
    ON native_grant_requests(status, expires);
CREATE TABLE IF NOT EXISTS native_grant_auto_approval (
    owner TEXT PRIMARY KEY, pool_id TEXT NOT NULL
);
"""

BUDGET_KEYS = ("max_gpu_seconds", "max_elapsed_seconds", "max_artifact_bytes")
LIMIT_KEYS = ("max_attempts_per_job", "max_attempts", "max_queued_jobs")
PAGE_LIMIT = 32


def grant_rule(owner, body):
    return dict(principal=owner, templates=["duet.vector4.panel.v1"],
                expires_at=body["expires_at"], max_jobs=body["limits"]["max_attempts"],
                budgets=body["budgets"], native_limits=dict(
                    body["limits"], owner_priority="always", max_concurrent_gpu_campaigns=1))


def fits_pool(rule, pool, now):
    if (pool is None or rule["principal"] != pool["principal"]
            or not now < deadline(rule["expires_at"]) <= deadline(pool["expires_at"])):
        return False
    limits, pool_limits = rule["native_limits"], pool["native_limits"]
    return (all(rule["budgets"][key] <= pool["budgets"][key] for key in BUDGET_KEYS)
            and all(limits[key] <= pool_limits[key] for key in LIMIT_KEYS)
            and all(not limits[key] or pool_limits[key] for key in ("autonomous_followup", "summary_export")))


def public_request(row, now):
    request = json.loads(row["body"])
    status = row["status"]
    if status in {"pending", "approved"} and row["expires"] <= now:
        status = "expired"
    return dict(id=row["id"], status=status, grant_id=row["id"] if status == "approved" else None,
                approval=row["approval"], pool_id=row["pool_id"], request=request)


def find(db, identifier, owner=None):
    if owner is None:
        row = db.execute("SELECT * FROM native_grant_requests WHERE id=?", (identifier,)).fetchone()
    else:
        row = db.execute("SELECT * FROM native_grant_requests WHERE id=? AND owner=?",
                         (identifier, owner)).fetchone()
    if row is None:
        wire.fail(404, "not_found", "Grant request unavailable.")
    return row


def request_grant(db, policy, owner, body, now):
    encoded = wire.encode(body)
    prior = db.execute("SELECT * FROM native_grant_requests WHERE owner=? AND request_id=?",
                       (owner, body["request_id"])).fetchone()
    if prior is not None:
        if prior["body"] != encoded:
            wire.fail(409, "conflicting_replay", "The request ID already binds a different grant request.")
        return current_request(db, policy, prior, now)
    try:
        expiry = deadline(body["expires_at"])
    except (ValueError, OverflowError):
        wire.fail(422, "invalid_grant_expiry", "Provide a valid expiry with a time zone.")
    if expiry <= now or body["limits"]["max_attempts_per_job"] > body["limits"]["max_attempts"]:
        wire.fail(422, "invalid_grant_limits", "The expiry and attempt limits must allow a future grant.")
    unresolved = db.execute("""
        SELECT count(*) FROM native_grant_requests WHERE owner=? AND status='pending' AND expires>?
        """, (owner, now)).fetchone()[0]
    if unresolved >= PAGE_LIMIT:
        wire.fail(429, "grant_request_limit", "Too many pending grant requests.")
    automatic = db.execute("SELECT pool_id FROM native_grant_auto_approval WHERE owner=?",
                           (owner,)).fetchone()
    pool_id = automatic["pool_id"] if automatic is not None else None
    pool = policy.get("native_grants", {}).get(pool_id)
    auto = fits_pool(grant_rule(owner, body), pool, now)
    if auto:
        from .native import remaining

        capacity = remaining(db, pool_id, pool, include_pool=True)
        auto = (capacity["attempts"] >= body["limits"]["max_attempts"]
                and capacity["queue"] >= body["limits"]["max_queued_jobs"]
                and all(capacity[key] >= body["budgets"][key] for key in BUDGET_KEYS))
    identifier = "grant-" + secrets.token_hex(16)
    db.execute("""INSERT INTO native_grant_requests
        (id,owner,request_id,body,status,created,expires,decided,approval,pool_id) VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (identifier, owner, body["request_id"], encoded, "approved" if auto else "pending", now, expiry,
         now if auto else None, "automatic" if auto else None, pool_id if auto else None))
    return public_request(find(db, identifier, owner), now)


def current_request(db, policy, row, now):
    result = public_request(row, now)
    if result["status"] == "approved":
        rule = active_policy(db, policy, now)["native_grants"].get(row["id"])
        if rule is None:
            result.update(status="revoked", grant_id=None)
    return result


def active_policy(db, policy, now):
    static = policy.get("native_grants", {})
    active = dict(static)
    for row in db.execute("SELECT * FROM native_grant_requests WHERE status='approved' AND expires>?", (now,)):
        rule = grant_rule(row["owner"], json.loads(row["body"]))
        if (row["owner"] not in policy["principals"]
                or row["id"] in static or row["id"] in policy["grants"]):
            continue
        if row["pool_id"] is not None:
            if not fits_pool(rule, static.get(row["pool_id"]), now):
                continue
            rule["pool_id"] = row["pool_id"]
        active[row["id"]] = rule
    return dict(policy, native_grants=active)


def manage(state, policy_path, action, identifier, now):
    """Use the host's owner-only SQLite ledger without stopping its service."""
    root = Path(state)
    info = root.lstat()
    path = root / "gateway.sqlite"
    if (root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077
            or path.is_symlink() or not path.is_file() or path.stat().st_uid != os.getuid()):
        wire.fail(403, "invalid_state", "Use the existing owner-only gateway ledger.")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        with db:
            policy = Policy(policy_path).load()
            if action == "list":
                rows = db.execute("""SELECT * FROM native_grant_requests
                    ORDER BY (status='pending' AND expires>?) DESC, created DESC LIMIT ?""",
                    (now, PAGE_LIMIT))
                settings = db.execute("SELECT owner,pool_id FROM native_grant_auto_approval ORDER BY owner")
                return dict(requests=[dict(public_request(row, now), principal=row["owner"]) for row in rows],
                            automatic=[dict(row) for row in settings])
            if action == "auto-on":
                pool = policy.get("native_grants", {}).get(identifier)
                if (pool is None or now >= deadline(pool["expires_at"])
                        or "submit" not in policy["principals"][pool["principal"]]["scopes"]):
                    wire.fail(422, "invalid_grant_pool", "Select an active owner-local native grant with submit scope.")
                db.execute("""INSERT INTO native_grant_auto_approval VALUES (?,?)
                    ON CONFLICT(owner) DO UPDATE SET pool_id=excluded.pool_id""",
                    (pool["principal"], identifier))
                return dict(principal=pool["principal"], automatic=True, pool_id=identifier)
            if action == "auto-off":
                if identifier not in policy["principals"]:
                    wire.fail(404, "not_found", "Principal unavailable.")
                db.execute("DELETE FROM native_grant_auto_approval WHERE owner=?", (identifier,))
                return dict(principal=identifier, automatic=False)
            row = find(db, identifier)
            before, after = {"approve": ("pending", "approved"), "deny": ("pending", "denied"),
                             "revoke": ("approved", "revoked")}[action]
            if row["status"] == after:
                return public_request(row, now)
            if row["status"] != before or (action == "approve" and
                    (public_request(row, now)["status"] == "expired"
                     or "submit" not in policy["principals"].get(row["owner"], {}).get("scopes", ()))):
                wire.fail(409, "grant_request_state", "This grant request cannot make that transition.")
            if action == "revoke":
                db.execute("UPDATE native_grant_requests SET status=?, decided=? WHERE id=?",
                           (after, now, identifier))
            else:
                db.execute("UPDATE native_grant_requests SET status=?, decided=?, approval=? WHERE id=?",
                           (after, now, "manual", identifier))
            return public_request(find(db, identifier), now)
