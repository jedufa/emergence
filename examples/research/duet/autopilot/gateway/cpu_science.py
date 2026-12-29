"""Finite CPU reductions in the existing Coordinator. No remote command or path inputs."""
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

from . import panel, wire
from .policy import authorized_principal, deadline

D4 = "duet.d4.pilot.v1"
MIXED = "duet.eimf.mixed.v1"
LIFE = "duet.lifetime.feedback.v1"
HISTORY = "duet.lifetime.history.v1"
ROUTES = {
    D4: ("Four-arm D4 ecology replay", "Published pilot founder, shared fields, baseline and three interventions."),
    MIXED: ("EIMF behavior analysis", "Retrospective mixed draw with extinct cases. No learning inference."),
    LIFE: ("Lifetime feedback assay", "Single registered origin, switched, sham, scrambled and fixed copies."),
    HISTORY: ("Food memory evidence audit", "Archived stock, switched and sham. No independent replication."),
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline_cpu (
    item TEXT PRIMARY KEY REFERENCES pipeline_items(id), owner TEXT NOT NULL,
    template TEXT NOT NULL, shape TEXT NOT NULL, started REAL NOT NULL, deadline REAL NOT NULL,
    finished REAL, evidence BLOB, digest TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS one_cpu ON pipeline_cpu((1)) WHERE finished IS NULL;
"""


def matches(entry):
    return entry["proposal"]["template"] in ROUTES


def identity(revision, template):
    return wire.sha(wire.encode([revision, template]))


def catalogue(policy, owner, now):
    rule = policy.get("science_cpu", {})
    if not rule or rule["principal"] != owner or now >= deadline(rule["expires_at"]):
        return []
    return [dict(template=k, title=v[0], controls=v[1], grant_id=rule["grant_id"],
                 science_revision=rule["revision"], engine_sha256=identity(rule["revision"], k),
                 max_elapsed_seconds=rule["max_seconds"], cpu_workers=1, gpu_devices=0)
            for k, v in ROUTES.items() if k in rule["templates"]]


def authorize(policy, owner, entry, now, *, historical=False):
    proposal = entry["proposal"]
    route = next((r for r in catalogue(policy, owner, now) if r["template"] == proposal["template"]), None)
    if not route or entry["grant_id"] != route["grant_id"]:
        wire.fail(403, "invalid_grant", "CPU route requires a current owner-approved CPU grant.")
    scopes = authorized_principal(policy, owner, now).scopes
    if historical:
        if not {"read", "export"} <= scopes:
            wire.fail(403, "missing_scope", "Reading CPU evidence requires export scope.")
        return policy["science_cpu"]
    if not {"read", "submit", "control", "analysis", "export"} <= scopes:
        wire.fail(403, "missing_scope", "CPU investigations require analysis and export scopes.")
    if proposal["engine_sha256"] != route["engine_sha256"]:
        wire.fail(409, "source_changed", "Check the approved CPU science revision.")
    rule = policy["science_cpu"]
    if proposal["budget"]["max_elapsed_seconds"] > rule["max_seconds"]:
        wire.fail(422, "insufficient_budget", "CPU duration exceeds the owner limit.")
    return rule


def shape(entry):
    p = entry["proposal"]
    return wire.sha(wire.encode([p["engine_sha256"], p["parameters"]]))


def estimate(db, owner, entry, active, now):
    samples = [r[0] for r in db.execute("""SELECT finished-started FROM pipeline_cpu c
        JOIN pipeline_items i ON i.id=c.item WHERE c.owner=? AND shape=?
        AND i.state='completed' ORDER BY finished DESC LIMIT 16""", (owner, shape(entry)))]
    spent = max(0, now-active["started"]) if active else 0
    cap = entry["proposal"]["budget"]["max_elapsed_seconds"]
    seconds = math.ceil(statistics.median(samples)-spent) if samples else None
    if seconds is not None and seconds <= 0:
        seconds = None
    return dict(seconds=seconds, method="history" if seconds else "uncalibrated",
                samples=len(samples), cap_seconds=max(0, math.ceil(cap-spent)))


def admit(db, owner, item, entry, policy, now):
    rule = authorize(policy, owner, entry, now)
    cap = entry["proposal"]["budget"]["max_elapsed_seconds"]
    if now + cap > deadline(rule["expires_at"]):
        wire.fail(403, "grant_expiring", "CPU grant expires within the requested duration.")
    db.execute("INSERT INTO pipeline_cpu VALUES(?,?,?,?,?,?,NULL,NULL,NULL)",
               (item, owner, entry["proposal"]["template"], shape(entry), now, now+cap))
    db.execute("UPDATE pipeline_items SET state='active',updated=? WHERE id=?", (panel.utc(now), item))


def evidence(db, item):
    row = db.execute("SELECT * FROM pipeline_cpu WHERE item=?", (item,)).fetchone()
    if not row or row["finished"] is None:
        return None
    if wire.sha(row["evidence"]) != row["digest"]:
        wire.fail(503, "pipeline_integrity", "CPU receipt failed its digest check.")
    return dict(sha256=row["digest"], **json.loads(row["evidence"]))


def compute(template, params):
    """Run only named public science front doors. Temporary files are private to the worker."""
    def invoke(*args):
        data = subprocess.check_output([sys.executable, "-BS", "-m", "tools.eiel", "assist", *args])
        result = json.loads(data)
        if result.get("ok") is not True:
            raise ValueError("science audit failed")
        return result

    with tempfile.TemporaryDirectory() as work:
        study = Path(work) / "study"
        if template == D4:
            request = Path(work) / "request.json"
            request.write_bytes(wire.encode(dict(schema="duet.d4.cpu.v1", cohort="pilot",
                                                 origins=[params["origin"]])))
            run = invoke("d4", "run", request, study, "--jobs", "1")
            audit = invoke("d4", "audit", study)
            if (audit["receipt"] != run["receipt"] or audit["complete"] != 4
                    or not audit["joined"] or audit["state"] != "complete"):
                raise ValueError("incomplete D4 replay")
            return audit
        if template == MIXED:
            from examples.research.duet.eimf import investigate, records
            sealed = records.seal("investigate", investigate.build())
            result = records.unseal(sealed, "investigate")
            return dict(sha256=sealed["sha256"], scope=result["scope"], study=result["study"],
                        learning=result["learning"], waves=[{k: v for k, v in w.items() if k != "cases"}
                                                            for w in result["waves"]])
        mode = ["--demo", "--jobs", "1"] if template == LIFE else ["--history", "--stock", params["stock"]]
        result = invoke("investigate", "lifetime", *mode, "--out", study)
        audit = invoke("investigate", "lifetime", "--audit", study, "--expect", result["receipt_sha256"])
        if audit["receipt_sha256"] != result["receipt_sha256"] or audit["validity"] != "VALID":
            raise ValueError("lifetime receipt mismatch")
        return audit


def _launch(service, rule, entry, seconds):
    source = Path(rule["checkout"])
    # The source tree is installed by the owner. Never accept a repository or executable from an API client.
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
    output = tempfile.TemporaryFile()
    proposal = entry["proposal"]
    command = ["/usr/bin/nice", "-n", "15", "/usr/bin/prlimit", "--as=1610612736", "--fsize=67108864",
               "--cpu=" + str(seconds), sys.executable, "-B", "-m", __name__,
               rule["revision"], proposal["template"], wire.encode(proposal["parameters"]).decode()]
    try:
        proc = subprocess.Popen(command, cwd=source, env=env, stdin=subprocess.DEVNULL,
                                stdout=output, start_new_session=True)
    except OSError:
        output.close()
        raise
    service.cpu_process = (proc, output, time.monotonic() + seconds)


def storage_ready():
    try:
        return shutil.disk_usage(tempfile.gettempdir()).free >= 2 * 1024**3
    except OSError:
        return False


def abort(service, reason):
    process = getattr(service, "cpu_process", None)
    if process and process[0].poll() is None:
        try:
            os.killpg(process[0].pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return None
    return dict(audit_state="failed", reason=reason)


def poll(service, policy, row, entry, now):
    """Poll without waiting under the ledger lock. Restart only a bounded deterministic replay."""
    process = getattr(service, "cpu_process", None)
    error = None
    try:
        rule = authorize(policy, row["owner"], entry, now)
        if policy["emergency_stop"] or policy.get("pipeline_enabled") is not True:
            error = "operator_hold"
        elif now >= row["deadline"] or (process and time.monotonic() >= process[2]):
            error = "deadline_expired"
        elif not process:
            if not storage_ready():
                return None
            _launch(service, rule, entry, max(1, math.ceil(row["deadline"]-now)))
            return None
    except wire.Error as exc:
        error = exc.code
    except (OSError, KeyError, ValueError):
        error = "cpu_unavailable"
    if error:
        return abort(service, error)
    if process:
        proc, output, _ = process
        if proc.poll() is None:
            return None
        if proc.returncode == 0:
            try:
                output.seek(0)
                data = output.read(wire.SUMMARY_BYTES+1)
                if len(data) <= wire.SUMMARY_BYTES:
                    return dict(audit_state="verified_complete", result=json.loads(data),
                                science_revision=rule["revision"], controls=ROUTES[row["template"]][1])
            except (ValueError, OSError):
                pass
    return dict(audit_state="failed", reason=error or "cpu_execution_failed")


if __name__ == "__main__":
    revision, template, raw = sys.argv[1:]
    if (template not in ROUTES or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != revision
            or subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"])):
        raise SystemExit("unapproved science checkout")
    print(wire.encode(compute(template, json.loads(raw))).decode())
