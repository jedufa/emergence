"""One owner-reserved matched replication per verified parent snapshot.

The slow inventory audit runs offline. The coordinator consumes only an
owner-pinned Assist reservation and records its use in the same transaction
as the frozen plan. Historical replay requires no reservation.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from tools.assist import research
from . import panel, wire
from .policy import deadline, private_file

SCHEMA = "erg.vector4.reservation.v1"


def prepare(inventory, spec, registry, public, expires_at):
    """Owner CLI only. Supply the verified current public checkout and shared registry."""
    raw = private_file(inventory, limit=256 * 1024**2)
    coverage = json.loads(raw, object_pairs_hook=wire.unique)
    now = time.time()
    if not (
        coverage.get("complete") is True
        and coverage.get("admission_authority") is True
        and coverage.get("limitations") == []
        and isinstance(coverage.get("sources"), list)
        and coverage["sources"]
        and all(isinstance(s, str) and s.strip() for s in coverage["sources"])
        and deadline(coverage["observed_utc"]) <= now < deadline(expires_at)
        and deadline(expires_at) <= deadline(coverage["valid_until"])
    ):
        raise ValueError("Missing or incomplete private allocation coverage")
    keys = coverage["identifiers"]
    if (
        not isinstance(keys, list)
        or not keys
        or any(type(k) is not int or not 0 <= k < 2**32 for k in keys)
    ):
        raise ValueError("Invalid private allocation inventory")
    design = research.load(spec)
    research.design(design)
    if (
        design["backend"] != "cuda"
        or "field_first" not in design
        or design["stride"] != 1
    ):
        raise ValueError("Require disjoint contiguous founder and field ranges")
    if design["founders"] > 8192:
        raise ValueError("Too many founders")
    registry = registry.resolve()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=public, text=True).strip()

    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Uncommitted allocation sources")
    with tempfile.TemporaryDirectory() as work:
        reserved = Path(work) / "private.txt"
        with reserved.open("w") as stream:
            for k in keys:
                stream.write(f"{k}\n")
        frozen = Path(work) / "spec.json"
        frozen.write_bytes(research.encode(design))
        subprocess.run(
            [
                sys.executable,
                "-EBS",
                "-m",
                "tools.eiel",
                "assist",
                "experiment",
                str(frozen),
                "--registry",
                str(registry),
                "--reserved",
                str(reserved),
            ],
            cwd=public,
            check=True,
            stdout=subprocess.DEVNULL,
        )
    if git("rev-parse", "HEAD") != revision or git(
        "status", "--porcelain", "--untracked-files=normal"
    ):
        raise ValueError("Changed allocation sources")
    seal = research.verify(registry / design["name"], design)
    return dict(
        schema=SCHEMA,
        folder=str(registry / design["name"]),
        manifest_sha256=seal,
        coverage_sha256=wire.sha(raw),
        public_revision=revision,
        expires_at=expires_at,
        coverage_valid_until=coverage["valid_until"],
        source_revision=panel.source_revision(),
    )


def active(rule, revision, now):
    try:
        return (
            rule["schema"] == SCHEMA
            and rule["source_revision"] == revision
            and now
            < deadline(rule["expires_at"])
            <= deadline(rule["coverage_valid_until"])
            and len(bytes.fromhex(rule["public_revision"])) == 20
            and len(bytes.fromhex(rule["coverage_sha256"])) == 32
            and len(bytes.fromhex(rule["manifest_sha256"])) == 32
        )
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return False


def parent(service, owner, proposal):
    row = service.row("jobs", owner, proposal["parent_job_id"])
    job = json.loads(row["payload"])
    snap = service.snapshot(row, proposal["parent_snapshot_id"])
    if (
        row["state"] != "completed"
        or job["state"] != row["state"]
        or job["id"] != row["id"]
        or job["template_or_analysis"] != panel.REAL
        or snap["snapshot_id"] != proposal["parent_snapshot_id"]
        or snap["truncated"]
        or job["audit_state"] != "verified_complete"
        or snap["audit_state"] != "verified_complete"
        or job["latest_snapshot_id"] != proposal["parent_snapshot_id"]
        or snap["job_id"] != row["id"]
        or not job["verified_receipt_sha256"]
        or snap["native_receipt_sha256"] != job["verified_receipt_sha256"]
    ):
        wire.fail(
            409, "parent_unverified", "A verified completed native panel is required."
        )
    saved = service.row("plans", owner, row["plan_id"])
    plan = json.loads(saved["payload"])
    if (
        not service.plan_valid(plan, saved["native"])
        or plan["plan_sha256"] != job["plan_sha256"]
        or plan["plan_sha256"] != snap["plan_sha256"]
        or plan["id"] != row["plan_id"]
        or plan["id"] != job["plan_id"]
        or plan["source_revision"] != job["source_revision"]
        or plan["source_revision"] != snap["source_revision"]
        or plan["analysis_sha256"] != snap["analysis_sha256"]
        or plan["analysis_sha256"] != panel.ANALYSIS
        or job["engine_sha256"] != plan["engine_sha256"]
        or job["progress"]["assigned_rows"] != snap["assigned_rows"]
        or job["progress"]["committed_rows"] != snap["committed_rows"]
        or snap["missing_rows"]
        or snap["assigned_rows"] != snap["committed_rows"]
        or snap["assigned_rows"] != plan["estimate"]["assigned_rows"]
    ):
        wire.fail(
            409, "parent_unverified", "The parent plan or receipt did not verify."
        )
    before = plan["proposal"]
    if any(
        before[k] != proposal[k] for k in ("analysis_id", "engine_sha256", "template")
    ) or any(
        before["parameters"][k] != v
        for k, v in proposal["parameters"].items()
        if k != "max_batch_width"
    ):
        wire.fail(
            422,
            "different_design",
            "Match the parent engine, analysis, cohort size and ordered arms.",
        )
    return saved["native"]


def identity(snapshot, rule):
    # Expiry may be extended within the same attested coverage window.
    binding = {key: value for key, value in rule.items() if key != "expires_at"}
    return "fresh-" + wire.sha(wire.encode([snapshot, binding]))


def authorize(service, policy, proposal, now, *, item=None, through=None):
    snapshot = proposal["parent_snapshot_id"]
    rule = approval(policy, snapshot)
    if not snapshot or not active(rule, service.revision, now):
        wire.fail(
            409,
            "allocation_unavailable",
            "This parent has no current approved fresh allocation.",
        )
    if through is None:
        through = now + proposal["budget"]["max_elapsed_seconds"]
    if through > deadline(rule["expires_at"]):
        wire.fail(
            409,
            "allocation_expiring",
            "The allocation must cover the execution allowance.",
        )
    if item is not None:
        saved = service.db.execute(
            "SELECT value FROM metadata WHERE key=?", ("replication:" + item,)
        ).fetchone()
        if not saved or saved["value"] != identity(snapshot, rule):
            wire.fail(409, "allocation_integrity", "The queued allocation changed.")
    return rule


def lookup(
    service, policy, owner, proposal, now, *, frozen=None, item=None, through=None
):
    """No client-supplied paths or seed values. Return the exact locally approved vector."""
    snapshot = proposal["parent_snapshot_id"]
    rule = authorize(service, policy, proposal, now, item=item, through=through)
    original = parent(service, owner, proposal)
    if (
        frozen is None
        and service.db.execute(
            """SELECT 1 FROM pipeline_items WHERE state='waiting' AND id IS NOT ?
        AND json_extract(entry,'$.proposal.template')=?
        AND json_extract(entry,'$.proposal.parent_snapshot_id')=?""",
            (item, panel.REAL, snapshot),
        ).fetchone()
    ):
        wire.fail(409, "allocation_pending", "This replication is already waiting.")
    try:
        folder = Path(rule["folder"])
        if not folder.is_absolute() or folder.resolve() != folder:
            raise ValueError("reservation path")
        spec = research.load(folder / "spec.json")
        if (
            spec["name"] != folder.name
            or spec["backend"] != "cuda"
            or "field_first" not in spec
            or spec["stride"] != 1
            or spec["founders"] != proposal["parameters"]["founders"]
            or research.verify(folder, spec) != rule["manifest_sha256"]
        ):
            raise ValueError("reservation mismatch")
        seeds, fields, _ = research.design(spec)
        keys = set(seeds) | set(fields)
        if any(
            int(row.split()[i]) in keys for row in original.splitlines() for i in (0, 4)
        ):
            raise ValueError("parent key reuse")
        if any(2738000000 <= k < 2739000000 for k in keys):
            raise ValueError("rehearsal key reuse")
        p = proposal["parameters"]
        if (
            spec.get("prefix", 57600) != p["prefix_ticks"]
            or spec.get("ticks", 14400) != p["challenge_ticks"]
            or spec["arms"]
            != [
                [a["arm_id"], a["mode"], a["law"], a["intervention"]] for a in p["arms"]
            ]
            or spec["contrasts"]
            != [
                [a["arm_id"], p["control_arm"]]
                for a in p["arms"]
                if a["arm_id"] != p["control_arm"]
            ]
        ):
            raise ValueError("arm or timing mismatch")
        data = research.artifacts(spec)["plan.txt"]
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        IndexError,
        AttributeError,
    ):
        wire.fail(
            409,
            "allocation_integrity",
            "The reserved matched panel could not be verified.",
        )
    allocation = identity(snapshot, rule)
    # Include expired and unused frozen plans. Never recycle exposed allocations.
    for row in service.db.execute(
        "SELECT id,payload,native FROM plans WHERE json_extract(payload,'$.allocation_id') LIKE 'fresh-%'"
    ):
        prior = json.loads(row["payload"])
        if frozen is not None and row["id"] == frozen["id"]:
            continue
        if not service.plan_valid(prior, row["native"]):
            wire.fail(
                409,
                "allocation_integrity",
                "Earlier replication plan failed verification.",
            )
        if prior["proposal"]["parent_snapshot_id"] == snapshot:
            wire.fail(
                409,
                "allocation_consumed",
                "The parent already has a frozen replication.",
            )
        if any(
            int(r.split()[i]) in keys
            for r in row["native"].splitlines()
            for i in (0, 4)
        ):
            wire.fail(
                409,
                "allocation_consumed",
                "A prior replication reserved overlapping keys.",
            )
    if frozen is not None and (
        allocation != frozen["allocation_id"]
        or wire.sha(data) != frozen["native_plan_sha256"]
    ):
        wire.fail(409, "allocation_integrity", "The approved reservation changed.")
    return dict(
        data=data,
        allocation_id=allocation,
        registry_revision="assist-" + rule["manifest_sha256"],
    )


def recheck(service, policy, owner, plan, now, *, through=None):
    if (
        plan["proposal"]["design_role"] == "replication"
        and plan["proposal"]["template"] == panel.REAL
    ):
        lookup(
            service, policy, owner, plan["proposal"], now, frozen=plan, through=through
        )


def approval(policy, snapshot):
    approvals = policy.get("replication_reservations", {})
    return approvals.get(snapshot) if isinstance(approvals, dict) else None


def still_approved(plan, policy, now, *, through=None):
    if plan["proposal"]["design_role"] != "replication":
        return True
    snapshot = plan["proposal"]["parent_snapshot_id"]
    rule = approval(policy, snapshot)
    return (
        active(rule, plan["source_revision"], now)
        and (through is None or through <= deadline(rule["expires_at"]))
        and plan["allocation_id"] == identity(snapshot, rule)
    )


def description(policy, revision, now):
    text = "Exploratory historical cohort, at most 8192 founders, S2400 and 128-wide batches."
    rules = policy.get("replication_reservations")
    if isinstance(rules, dict) and any(
        active(rule, revision, now) for rule in rules.values()
    ):
        return (
            text
            + " Replication requires a matching, unused owner reservation for the verified parent."
        )
    return text + " Fresh replication unavailable."


def describe(plan, data):
    if plan["proposal"]["design_role"] != "replication":
        return (
            "The cohort reuses the public rehearsal founders.",
            "This exploratory panel uses a repeated historical cohort. Uncertainty is unavailable. No fresh-founder or confirmatory replication claim.",
            "The public rehearsal cohort and frozen arm order regenerate the exact native assignments.",
        )
    first = data.split(b"\n", 1)[0].split()
    parent_id = plan["proposal"]["parent_snapshot_id"]
    return (
        f"Reserved independent founder and field allocation {plan['allocation_id']} for {parent_id}.",
        "Matched replication on an owner-reserved cohort. A separate statistical assessment is required.",
        f"Start founders at {int(first[0])} and fields at {int(first[4])}. Increment each by one per founder, repeating the frozen arm order.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(
        description="Reserve one vector4 replication through the owner Assist registry."
    )
    for name in ("inventory", "spec", "registry", "public", "output"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--expires-at", required=True)
    args = vars(cli.parse_args())
    output = args.pop("output")
    # Reserve the destination before consuming a one-use allocation.
    with os.fdopen(
        os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
    ) as out:
        try:
            out.write(wire.encode(prepare(**args)))
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            output.unlink()
            raise
