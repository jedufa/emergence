"""Bounded native admission and a single worker using canonical Launchpad."""
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import uuid

from . import grants, native_commission, observe, panel, wire
from .policy import deadline

GIB = 1024**3


def approved(policy, owner, grant_id, now):
    row = policy.get("native_grants", {}).get(grant_id)
    if row is None or row["principal"] != owner or now >= deadline(row["expires_at"]):
        wire.fail(403, "invalid_grant", "A current owner-local native grant is required.")
    return row


def enabled(policy, now=None):
    receipt = policy.get("native_rehearsal", {})
    return (policy.get("native_enabled") is True and not policy["emergency_stop"]
            and receipt.get("status") == "SUCCESS"
            and receipt.get("engine_sha256") == engine()
            and (now is None or any(now < deadline(rule["expires_at"])
                                    for rule in policy.get("native_grants", {}).values())))


def engine():
    from engine.campaigns.registry import DUET_VECTOR4_SOURCE_SHA256
    return DUET_VECTOR4_SOURCE_SHA256


def compile_plan(proposal, plan_id, now, revision):
    p = proposal["parameters"]
    if (proposal["engine_sha256"] != engine() or proposal["design_role"] != "exploratory"
            or proposal["parent_job_id"] is not None
            or p["founders"] > 38 or p["prefix_ticks"] != 57600
            or p["challenge_ticks"] != 14400 or p["max_batch_width"] > 128
            or proposal["budget"]["max_gpu_seconds"] < 120
            or proposal["budget"]["max_elapsed_seconds"] < 120):
        wire.fail(422, "unsupported_native_design", "Use an exploratory historical cohort, at most 38 founders, S2400, and width at most 128.")
    conditions = {(m, law, action) for m in range(3)
                  for law, action in [(0, 0), (2, 0), (0, 4)] + ([(0, 1), (0, 2)] if m else [])}
    if any((a["mode"], a["law"], a["intervention"]) not in conditions for a in p["arms"]):
        wire.fail(422, "unsupported_native_design", "The condition is outside the commissioned vector4 inventory.")
    budget = proposal["budget"]
    if budget["max_artifact_bytes"] < 4 * GIB:
        wire.fail(422, "insufficient_budget", "The canonical native envelope requires four GiB of reserved storage.")
    # Reuse the public historical rehearsal cohort. No fresh-founder or
    # confirmatory replication claim is admitted by this initial route.
    native = "".join(
        f"{2738000000 + (717217*i+18941) % 1000000} {a['mode']} {a['law']} {a['intervention']} "
        f"{2738500000+i} 57600 14400\n"
        for i in range(p["founders"]) for a in p["arms"]
    ).encode()
    structural = dict(proposal, template=panel.FIXTURE, engine_sha256=panel.ENGINE)
    plan, _, _ = panel.compile_fixture(structural, 0, plan_id, now, revision)
    plan.update(proposal=proposal, engine_sha256=engine(), native_plan_sha256=wire.sha(native))
    plan["estimate"].update(reserved_bytes=4*GIB, estimate_method="S2400 logical ceiling; reused public rehearsal cohort")
    core = {k:v for k,v in plan.items() if k != "plan_sha256"}
    return dict(core, plan_sha256=wire.sha(wire.encode(core))), native


def remaining(db, grant_id, rule, *, include_pool=False, exclude_job=None):
    account = """
        WITH account(id) AS (
            SELECT ? UNION SELECT id FROM native_grant_requests WHERE pool_id=?
        )
    """
    group = (grant_id, grant_id if include_pool else None)
    spent = db.execute(account + """SELECT count(*),
        coalesce(sum(coalesce(charged_gpu,reserved_gpu)),0),
        coalesce(sum(coalesce(elapsed,reserved_wall)),0), coalesce(sum(reserved_storage),0)
        FROM native_attempts WHERE grant_id IN (SELECT id FROM account)""", group).fetchone()
    reserved = [json.loads(row[0]) for row in db.execute(account + """
        SELECT budget FROM jobs AS job WHERE grant_id IN (SELECT id FROM account)
        AND (? IS NULL OR job.id != ?) AND state IN ('queued','running','held','paused')
        AND NOT EXISTS (SELECT 1 FROM native_attempts WHERE job_id=job.id)
        """, (*group, exclude_job, exclude_job))]
    queued = db.execute(account + """
        SELECT count(*) FROM jobs WHERE grant_id IN (SELECT id FROM account)
        AND state='queued'""", group).fetchone()[0]
    limits = rule["native_limits"]
    return dict(attempts=max(0, limits["max_attempts"] - spent[0] - len(reserved)),
                queue=max(0, limits["max_queued_jobs"] - queued), **{
        key: max(0, math.floor(rule["budgets"][key] - amount - sum(b[key] for b in reserved)))
        for key, amount in zip(grants.BUDGET_KEYS, spent[1:])
    })


def grant_remaining(db, policy, grant_id, *, exclude_job=None):
    rules = policy["native_grants"]
    rule = rules[grant_id]
    pool_id = rule.get("pool_id")
    own = remaining(db, grant_id, rule, include_pool=pool_id is None, exclude_job=exclude_job)
    if pool_id is not None:
        pooled = remaining(db, pool_id, rules[pool_id], include_pool=True, exclude_job=exclude_job)
        return {key: min(own[key], pooled[key]) for key in own}
    return own


def reserve(service, owner, policy, grant_id, budget, now, *, exclude_job=None):
    approved(policy, owner, grant_id, now)
    if not enabled(policy, now):
        wire.fail(503, "native_disabled", "Native commissioning is unavailable.")
    available = grant_remaining(service.db, policy, grant_id, exclude_job=exclude_job)
    if exclude_job is None and available["queue"] < 1:
        wire.fail(429, "queue_full", "The native grant queue is full.")
    if available["attempts"] < 1 or any(budget[key] > available[key] for key in grants.BUDGET_KEYS):
        wire.fail(429, "grant_budget", "The native cumulative grant budget is exhausted.")


def tick(service):
    if getattr(service, "native_worker", None) is not None and service.native_worker.is_alive():
        return
    with service.transaction():
        policy = grants.active_policy(service.db, service.policy.load(), service.clock())
        row = service.db.execute("""SELECT * FROM jobs WHERE grant_id IS NOT NULL
            AND json_extract(payload,'$.template_or_analysis')=? AND state IN ('queued','running')
            ORDER BY seq LIMIT 1""", (panel.REAL,)).fetchone()
        if row is None:
            return
        job = json.loads(row["payload"])
        if row["state"] == "running":
            job.update(state="held", holds=[dict(code="recovery_required",
                message="The worker restarted. Retained native evidence requires reconciliation.", retryable=False)])
            service.save_job(row, job, service.clock(), "hold")
            return
        now = service.clock()
        if now >= row["deadline"]:
            job.update(state="failed", terminal_reason="deadline_expired")
            service.save_job(row, job, now)
            return
        try:
            approved(policy, row["owner"], row["grant_id"], now)
        except wire.Error:
            job.update(state="held", terminal_reason="invalid_grant")
            service.save_job(row, job, now, "hold")
            return
        if not enabled(policy, now):
            return
        try:
            if native_commission.occupancy():
                return
        except ValueError:
            return
        job.update(state="running", generation=job["generation"]+1)
        service.save_job(row, job, service.clock())
        service.native_worker = threading.Thread(target=work, args=(service, row["id"]), daemon=True)
    service.native_worker.start()


def retire_completed(root, report, content, revision, identifier):
    from engine.campaigns.report_only_closeout import closeout_report_only_run_v1
    from engine.campaigns.root_retirement import RootRetirementError

    # A supervised relay can still be releasing its references after the
    # native receipt becomes terminal. Retry only this transient guard.
    until = time.monotonic() + 30
    while True:
        try:
            return closeout_report_only_run_v1(
                report_path=report, report_markdown=content, roots=[root],
                source_commit=revision, run_id=identifier, apply=True,
            )
        except RootRetirementError as error:
            if "live process references block retirement" not in str(error) or time.monotonic() >= until:
                raise
            time.sleep(1)


def work(service, identifier):
    began = time.monotonic()
    stop_reason = None
    attempt = None
    root = None
    try:
        # The same device lease also covers the owner-local hardware rehearsal.
        with (service.root / "native-device.lock").open("a+b") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with service.transaction():
                row = service.db.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone()
                job = json.loads(row["payload"])
                policy = grants.active_policy(service.db, service.policy.load(), service.clock())
                rule = approved(policy, row["owner"], row["grant_id"], service.clock())
                now = service.clock()
                if job["state"] != "running":
                    return
                if native_commission.occupancy():
                    raise ValueError("owner_priority")
                frozen = service.row("plans", row["owner"], row["plan_id"])
                plan, data = json.loads(frozen["payload"]), frozen["native"]
                if not service.plan_valid(plan,data) or plan["source_revision"] != service.revision:
                    raise ValueError("plan_integrity")
                budget = json.loads(row["budget"])
                reserve(service, row["owner"], policy, row["grant_id"], budget, now,
                        exclude_job=identifier)
                hard_limit = min(
                    began + budget["max_gpu_seconds"],
                    began + budget["max_elapsed_seconds"],
                    time.monotonic() + min(row["deadline"], deadline(rule["expires_at"])) - now,
                )
                if hard_limit - time.monotonic() <= 60:
                    raise ValueError("deadline_expired")
                attempt = "attempt-" + uuid.uuid4().hex
                service.db.execute("""INSERT INTO native_attempts VALUES(?,?,?,?,?,?,NULL,NULL,?,?)""",
                    (attempt,row["grant_id"],identifier,service.clock(),budget["max_gpu_seconds"],
                     budget["max_elapsed_seconds"],"reserved",budget["max_artifact_bytes"]))
            checkout = Path(__file__).resolve().parents[5]
            sys.path.insert(0,str(checkout/"examples/research/duet/experience/cuda"))
            from vector4_provider import DuetProvider, panel_spec
            from engine.campaigns.baseline_v1 import BASELINE_PROFILE_ID, BaselineDeclarationV1, BaselineDeviationV1
            from engine.campaigns.execution_front_door_v1 import ExecutionRequestV2, execute_request_v2
            from engine.campaigns.providers import ExecutionProviderRegistryV1
            from engine.campaigns.root_retirement import CANONICAL_RUNTIME_ROOTS
            parent = Path(policy["native_runtime_root"])
            if parent.resolve()!=parent or not any(p in parent.parents for p in CANONICAL_RUNTIME_ROOTS):
                raise ValueError("invalid_native_root")
            root = parent/identifier
            root.mkdir(mode=0o700,parents=True,exist_ok=False)
            assignments = root/"assignments.txt"
            assignments.write_bytes(data)
            spec = root/"campaign.json"
            spec.write_bytes(wire.encode(panel_spec(root/"run","followup",assignments,budget["max_elapsed_seconds"])))
            declarations = {
                "authority.device_fallback":"The Duet device is pinned with no fallback.",
                "checkpoint.acs_two_slot":"Duet retains a committed assignment prefix.",
                "checkpoint.native_streamed":"Duet retains immutable committed chunks.",
                "evolution.full_evolution":"Duet uses its distinct ecological assay.",
                "runtime.production_cuda":"Duet uses its registered vector4 implementation.",
                "science.wrc_variability":"Duet uses the fixed S2400 observation profile.",
            }
            request = ExecutionRequestV2(purpose="simulation",campaign_spec=str(spec),
                baseline=BaselineDeclarationV1(BASELINE_PROFILE_ID,"development",
                    tuple(BaselineDeviationV1(k,v) for k,v in declarations.items())))

            def guard(run, pid):
                nonlocal stop_reason
                try:
                    with service.mutex:
                        current = grants.active_policy(service.db, service.policy.load(), service.clock())
                        approved(current, row["owner"], row["grant_id"], service.clock())
                        state=service.db.execute("SELECT state FROM jobs WHERE id=?",(identifier,)).fetchone()[0]
                    if state!="running":
                        stop_reason="researcher_control"
                    elif not enabled(current):
                        stop_reason="operator_hold"
                    elif native_commission.occupancy():
                        stop_reason="owner_priority"
                    if pid is not None and (run/"status.json").is_file():
                        from .monitor import native_status
                        observed=native_status(run,None)
                        if observed is not None:
                            progress=observed[0]["progress"]
                            with service.transaction():
                                active=service.db.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone()
                                view=json.loads(active["payload"])
                                if view["state"]=="running":
                                    view["progress"].update(
                                        assigned_rows=progress["total"],committed_rows=progress["completed"],
                                        committed_batches=progress["batches"],in_flight_rows=progress["in_flight"],
                                        logical_world_ticks=progress["logical_world_ticks"],
                                        physical_world_ticks=progress["physical_world_ticks"],
                                        active_batch_seconds=progress["batch_seconds"],
                                        eta_seconds=math.ceil(progress["remaining_seconds"]) if progress["remaining_seconds"] is not None else None,
                                        eta_method="native_status",elapsed_seconds=time.monotonic()-began)
                                    if view["progress"] != json.loads(active["payload"])["progress"]:
                                        service.save_job(active,view,service.clock(),"progress")
                except (ValueError,wire.Error):
                    stop_reason="policy_or_inventory_unavailable"
                if time.monotonic()-began >= budget["max_gpu_seconds"]-60:
                    stop_reason="budget_drain"
                if stop_reason:
                    if pid is None:
                        raise ValueError(stop_reason)
                    if run.is_dir():
                        (run/"STOP").touch()
            registry=ExecutionProviderRegistryV1()
            registry.register(DuetProvider(hard_limit,60,boundary_guard=guard,
                max_width=plan["proposal"]["parameters"]["max_batch_width"]))
            result=execute_request_v2(request,repo_root=checkout,provider_registry=registry,
                                     before_execute_fn=lambda:guard(root/"run/durable/vector4/run",None))
            if not result.get("ok"):
                raise ValueError(stop_reason or "native_execution_failed")
            native_root=root/"run/durable/vector4/run"
            manifest_bytes = (native_root / "inputs/manifest.json").read_bytes()
            with observe.directory(None, str(native_root)) as folder:
                manifest, rows, receipts = observe.inventory(folder, data, wire.sha(manifest_bytes))
            if manifest.get("commit") != service.revision or manifest.get("source") != engine():
                raise ValueError("plan_integrity")
            # The provider has already run the original native verifier.
            if len(rows)!=plan["estimate"]["assigned_rows"]:
                raise ValueError("native_audit_incomplete")
            fields=panel.summary_values(plan["proposal"],rows)
            fields.update(assigned_rows=len(rows),committed_rows=len(rows))
            native_status=json.loads((native_root/"status.json").read_bytes())
            report = root.with_suffix(".md")
            content = ("# ERG Duet matched panel\n\n## Inputs\n\nFrozen gateway plan " +
                plan["plan_sha256"] + " and native assignment vector " + wire.sha(data) +
                ". The cohort reuses the public rehearsal founders.\n\n## Settings\n\n" +
                "Canonical ExecutionRequestV2, Duet vector4 sm_75, S2400. Source " + service.revision +
                ".\n\n## Results\n\n" + json.dumps(fields, sort_keys=True) +
                "\n\n## Limitations\n\nThis exploratory panel uses a repeated historical cohort. " +
                "Uncertainty is unavailable. No fresh-founder or confirmatory replication claim.\n\n" +
                "## Reproduction\n\nUse the pinned source and the gateway proposal with " +
                json.dumps(plan["proposal"]["parameters"], sort_keys=True) +
                ". The public rehearsal cohort and frozen arm order regenerate the exact native assignments.\n")
            retire_completed(root, report, content, service.revision, identifier)
            with service.transaction():
                service.db.execute("UPDATE native_attempts SET reserved_storage=0 WHERE id=?", (attempt,))
                row=service.db.execute("SELECT * FROM jobs WHERE id=?",(identifier,)).fetchone()
                job=json.loads(row["payload"])
                job["progress"].update(committed_rows=len(rows),committed_batches=len(receipts),
                    logical_world_ticks=native_status["logical_world_ticks"],
                    physical_world_ticks=native_status["physical_world_ticks"],
                    active_batch_seconds=native_status["batch_seconds"])
                charge = math.ceil(time.monotonic() - began)
                job["progress"].update(charged_gpu_seconds=charge, attempted_gpu_seconds=charge,
                                       elapsed_seconds=charge, in_flight_rows=0,
                                       eta_seconds=None, eta_method=None)
                service.publish(row,job,service.clock(),fields,wire.sha(wire.encode(receipts)),
                    ["Real CUDA result on the reused public rehearsal cohort. No fresh-founder replication claim.",
                     "The exact native provider audit passed against the frozen assignment vector."],complete=True)
    except Exception as error:
        # Keep raw diagnostics locally. Public errors use fixed reason codes.
        code=str(error) if str(error) in {"owner_priority","operator_hold","researcher_control",
            "policy_or_inventory_unavailable","budget_drain","plan_integrity","deadline_expired"} else "native_execution_failed"
        if root is not None and root.is_dir():
            (root/"worker-diagnostic.txt").write_text(type(error).__name__+": "+str(error))
        with service.transaction():
            row=service.db.execute("SELECT * FROM jobs WHERE id=?",(identifier,)).fetchone()
            job=json.loads(row["payload"])
            if job["state"] not in {"paused","cancelled"}:
                job.update(state="held" if code in {"owner_priority","operator_hold","budget_drain"} else "failed",
                           terminal_reason=code,holds=[dict(code=code,message="Native execution requires reconciliation.",retryable=False)])
                service.save_job(row,job,service.clock())
    finally:
        if attempt:
            elapsed=math.ceil(time.monotonic()-began)
            with service.transaction():
                service.db.execute("UPDATE native_attempts SET charged_gpu=?,elapsed=?,status=? WHERE id=?",
                                   (elapsed,elapsed,"settled",attempt))
