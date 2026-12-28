"""Owner-local, grant-accounted vector4 device rehearsal through Launchpad."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
import uuid

from .policy import Policy, deadline
from . import wire
from tools import resource_monitor

GRANT = "erg-duet-native-commissioning-v1"


def grant(policy):
    row = policy.load().get("native_grants", {}).get(GRANT)
    if row is None or time.time() >= deadline(row["expires_at"]):
        raise ValueError("A current owner-local native commissioning grant is required.")
    limits = row["native_limits"]
    if (row["templates"] != ["duet.vector4.panel.v1"]
            or limits["max_concurrent_gpu_campaigns"] != 1
            or limits["owner_priority"] != "always"):
        raise ValueError("The native grant requires the supported template and owner priority.")
    return row


def owns(pid, ancestor):
    for _ in range(64):
        if pid == ancestor:
            return True
        try:
            row = Path(f"/proc/{pid}/stat").read_text()
            pid = int(row[row.rfind(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            return False
        if pid <= 1:
            return False
    return False


def occupancy():
    report = resource_monitor.collect_gpu()
    if not report["available"] or not report["process_query_complete"]:
        raise ValueError("GPU process inventory is unavailable.")
    return [p for p in report["processes"] if not owns(p["pid"], os.getpid())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    policy = Policy(args.policy)
    rule = grant(policy)
    if occupancy():
        raise SystemExit("Owner GPU work is active. Rehearsal held.")
    state = args.state.resolve()
    if not state.is_dir() or state.is_symlink() or state.stat().st_mode & 0o077:
        raise ValueError("Expected the existing owner-only gateway state directory.")
    # This lease covers managed native work. Uncoordinated legacy processes
    # are detected at each boundary and the current native batch is drained.
    with (state / "native-device.lock").open("a+b") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(policy, rule, state)


def execute(policy, rule, state):
    checkout = Path(__file__).resolve().parents[5]
    cuda = checkout / "examples/research/duet/experience/cuda"
    sys.path.insert(0, str(cuda))
    from vector4_provider import DuetProvider, SOURCE, panel_spec, production, rehearsal_rows
    from engine.campaigns.baseline_v1 import (
        BASELINE_PROFILE_ID, BaselineDeclarationV1, BaselineDeviationV1,
    )
    from engine.campaigns.execution_front_door_v1 import ExecutionRequestV2, execute_request_v2
    from engine.campaigns.providers import ExecutionProviderRegistryV1
    from engine.campaigns.orchestration import atomic_write_json

    if production.source_id() != SOURCE:
        raise ValueError("The native production source differs from its pinned identity.")
    attempt = "rehearsal-" + uuid.uuid4().hex
    from engine.campaigns.root_retirement import CANONICAL_RUNTIME_ROOTS
    runtime_parent = Path(policy.load()["native_runtime_root"])
    if (runtime_parent.resolve() != runtime_parent
            or not any(parent in runtime_parent.parents for parent in CANONICAL_RUNTIME_ROOTS)):
        raise ValueError("The native run root requires a canonical lifecycle namespace.")
    root = runtime_parent / attempt
    root.mkdir(mode=0o700, parents=True)
    db = sqlite3.connect(state / "gateway.sqlite")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("""CREATE TABLE IF NOT EXISTS native_attempts (
        id TEXT PRIMARY KEY, grant_id TEXT NOT NULL, job_id TEXT NOT NULL,
        started REAL NOT NULL, reserved_gpu REAL NOT NULL, reserved_wall REAL NOT NULL,
        charged_gpu REAL, elapsed REAL, status TEXT NOT NULL, reserved_storage INTEGER NOT NULL)""")
    # The original rehearsal controller has a 3,600-second deadline. Reserve
    # that full bound before starting, including the native startup checks.
    gpu_cap = 3600
    wall_cap = 3600
    with db:
        db.execute("BEGIN IMMEDIATE")
        sums = db.execute("""SELECT count(*),
            coalesce(sum(coalesce(charged_gpu,reserved_gpu)),0),
            coalesce(sum(coalesce(elapsed,reserved_wall)),0), coalesce(sum(reserved_storage),0)
            FROM native_attempts WHERE grant_id=?""", (GRANT,)).fetchone()
        limits, budget = rule["native_limits"], rule["budgets"]
        if (sums[0] >= limits["max_attempts"]
                or sums[1] + gpu_cap > budget["max_gpu_seconds"]
                or sums[2] + wall_cap > budget["max_elapsed_seconds"]
                or sums[3] + 4 * 1024**3 > budget["max_artifact_bytes"]):
            raise ValueError("Insufficient cumulative grant budget for the device rehearsal.")
        db.execute("INSERT INTO native_attempts VALUES(?,?,?,?,?,?,NULL,NULL,?,?)",
                   (attempt, GRANT, attempt, time.time(), gpu_cap, wall_cap, "reserved", 4 * 1024**3))
    assignments = root / "assignments.txt"
    assignments.write_text("\n".join(rehearsal_rows()) + "\n")
    spec = root / "campaign.json"
    runtime = root / "run"
    atomic_write_json(spec, panel_spec(runtime, "rehearsal", assignments, wall_cap))
    deviations = {
        "authority.device_fallback": "Vector4 is fixed to the supported CUDA architecture.",
        "checkpoint.acs_two_slot": "The rehearsal recovers a committed assignment prefix.",
        "checkpoint.native_streamed": "The rehearsal resumes from immutable committed chunks.",
        "evolution.full_evolution": "Duet rehearses one ecological assay with a fixed native protocol.",
        "runtime.production_cuda": "The rehearsal uses the separate Duet CUDA implementation.",
        "science.wrc_variability": "The Duet rehearsal uses the bounded S2400 observation profile.",
    }
    declaration = BaselineDeclarationV1(
        BASELINE_PROFILE_ID, "development",
        tuple(BaselineDeviationV1(key, reason) for key, reason in deviations.items()),
    )
    request = ExecutionRequestV2(
        purpose="engineering", campaign_spec=str(spec), baseline=declaration,
    )
    started = time.monotonic()
    stop_reason = None

    def guard(run, pid):
        nonlocal stop_reason
        reason = None
        try:
            grant(policy)
            current = policy.load()
            if current["emergency_stop"]:
                reason = "operator_hold"
            elif occupancy():
                reason = "owner_priority"
        except (ValueError, wire.Error):
            reason = "policy_or_inventory_unavailable"
        if time.monotonic() - started >= gpu_cap - 60:
            reason = "budget_drain"
        if reason is None:
            return
        stop_reason = reason
        if pid is None:
            raise ValueError("Native start held by " + reason)
        if run.is_dir():
            (run / "STOP").touch()
        # The controller finishes its current native batch and commits it.

    providers = ExecutionProviderRegistryV1()
    providers.register(DuetProvider(started + wall_cap, 60, boundary_guard=guard))
    result = None
    status = "failed"
    try:
        result = execute_request_v2(
            request, repo_root=checkout, provider_registry=providers,
            before_execute_fn=lambda: guard(runtime / "durable/vector4/run", None),
        )
        status = "completed" if result.get("ok") else result.get("status", "failed")
        print(json.dumps(dict(attempt=attempt, status=status,
                              result_class=result.get("result_class"), stop_reason=stop_reason)), flush=True)
    finally:
        elapsed = math.ceil(time.monotonic() - started)
        # Conservatively charge all worker time as GPU time, including compilation.
        with db:
            db.execute("UPDATE native_attempts SET charged_gpu=?,elapsed=?,status=? WHERE id=?",
                       (elapsed, elapsed, status, attempt))
        atomic_write_json(root / "commissioning-result.json",
                          dict(attempt=attempt, grant=GRANT, status=status, stop_reason=stop_reason,
                               charged_gpu_seconds=elapsed, elapsed_seconds=elapsed,
                               charge_method="worker elapsed including compiler and startup",
                               result=result))
        db.close()


if __name__ == "__main__":
    main()
