"""Launchpad binding for a single D2 panel, with explicit CPU and CUDA admission."""

from __future__ import annotations

import json
from pathlib import Path
import time

from engine.campaigns.artifact_lifecycle import lifecycle_profile_contract_v1
from engine.campaigns.baseline_v1 import (
    BASELINE_PROFILE_ID, BaselineDeclarationV1, BaselineDeviationV1,
)
from engine.campaigns.compiler import compile_campaign
from engine.campaigns.contracts import ExecutionRouteContractV1
from engine.campaigns.execution_front_door_v1 import ExecutionRequestV2
from engine.campaigns.orchestration import atomic_write_json
from engine.campaigns.providers import ResidentBatchRequestV1
from engine.campaigns.qualification import EXECUTION_ROUTE_CONTRACT_SCHEMA_VERSION
from engine.campaigns.registry import DUET_D2_WORLD_BASE, DUET_D2_PROFILES, duet_d2_profile_registry_v1
from .science import (
    CUDA_BYTES, DISK_BYTES, REPO, digest, execution_sha256, file_digest,
    semantic_sha256, source_files, source_sha256, validate,
)


def campaign(request, root):
    req = validate(request)
    ticks = req["total_ticks"]
    step = min(ticks, req["dispatch_ticks"])
    points = req["checkpoint_ticks"]
    files = {f"source_{i}": p for i, p in enumerate(source_files())}
    return {
        "schema_version": "eiel_campaign_v1",
        "campaign_id": root.name,
        "description": "Duet D2 W32 matched panel " + semantic_sha256(req),
        "no_claims": "Unqualified engineering use. No intelligence claim.",
        "world": {"base": DUET_D2_WORLD_BASE},
        "policy": {"family": "duet_d2_state_table_v1"},
        "parameters": {"execution_sha256": execution_sha256(req),
                       "semantic_sha256": semantic_sha256(req),
                       "assignments": len(req["origins"]) * len(req["arms"])},
        "matrix": {
            "dimensions": [{"id": "origin", "values": [req["origins"][0]]},
                           {"id": "food", "values": [req["field"]]}],
            "seed_bindings": {"origin": "ecology", "food": "task"}, "expected_cells": 1,
        },
        "execution": {
            "execution_route_identity": "tick_native_execution_route_v1",
            "cancellation": False,
            "backend": "cpu_native" if req["backend"] == "cpu" else "cuda_resident",
            "total_ticks": ticks, "checkpoint_ticks": points,
            "resident_owner_span_ticks": ticks, "native_dispatch_window_ticks": step,
            "source_window_ticks": step, "event_window_capacity": 512 * step,
            "batch": {"mode": "explicit", "cells": 1},
            "budgets": {"disk_bytes": DISK_BYTES, "vram_bytes": CUDA_BYTES,
                        "wall_seconds": req["wall_seconds"]},
        },
        "checkpoints": {"acs_slots": 0}, "comparisons": {"reporting_parity": False},
        "artifact_lifecycle": lifecycle_profile_contract_v1(
            "SCIENCE_COMPACT", total_max_bytes=DISK_BYTES,
            checkpoint_schedule=[*points, ticks], checkpoint_authority="absolute_tick",
        ),
        "artifacts": {
            key: {"path": str(path), "sha256": file_digest(path), "kind": key}
            for key, path in files.items()
        },
        "output": {"runtime_root": str(root / "run"), "chronicle_archive_enabled": False},
    }


def compile_plan(req, root):
    return compile_campaign(campaign(req, root), registry=duet_d2_profile_registry_v1()).payload()


def execution_request(root):
    deviations = {
        "authority.device_fallback": "D2 pins the requested backend.",
        "checkpoint.acs_two_slot": "D2 verifies portable snapshots within each panel.",
        "checkpoint.native_streamed": "D2 uses canonical logical snapshots.",
        "evolution.full_evolution": "D2 is a bounded ecological assay.",
        "runtime.production_cuda": "D2 uses a dedicated engineering profile.",
        "science.wrc_variability": "D2 observes matched action and consequence histories.",
    }
    return ExecutionRequestV2(
        purpose="simulation", campaign_spec=str(root / "campaign.json"),
        baseline=BaselineDeclarationV1(
            BASELINE_PROFILE_ID, "development",
            tuple(BaselineDeviationV1(k, v) for k, v in deviations.items()),
        ),
    )


class Provider:
    """The registered owner of one physical D2 batch. No backend fallback."""

    def __init__(self, request):
        self.spec = validate(request)
        self.provider_id = "duet_d2_" + request["backend"]
        self.profile_id = DUET_D2_PROFILES[request["backend"]]
        self.source = source_sha256()
        self.check_gpu = None

    def execution_route_contract(self, plan, request=None):
        return ExecutionRouteContractV1(
            EXECUTION_ROUTE_CONTRACT_SCHEMA_VERSION, self.provider_id, self.profile_id,
            ({"component_id": "absolute_tick_time_contract"},
             {"component_id": "duet_d2_state_table_v1", "source": self.source}),
            ("cold_start", "first_tick", "ordinary_birth", "terminal_settlement"),
        )

    def translate_batch(self, plan, batch_id):
        batch, = plan["physical_batches"]
        cell, = plan["cells"]
        if (batch_id != batch["batch_id"] or plan["resolved_profile"] != self.profile_id
                or cell["parameters"]["execution_sha256"] != execution_sha256(self.spec)
                or cell["parameters"]["semantic_sha256"] != semantic_sha256(self.spec)
                or plan["execution"]["total_ticks"] != self.spec["total_ticks"]
                or plan["execution"]["checkpoint_ticks"] != [
                    *self.spec["checkpoint_ticks"], self.spec["total_ticks"]]):
            raise ValueError("D2 plan and requested execution disagree")
        return ResidentBatchRequestV1(
            profile_id=self.profile_id, batch_id=batch_id, cell_ids=(cell["cell_id"],),
            checkpoint_milestones=(), total_ticks=self.spec["total_ticks"],
            checkpoint_ticks=tuple(plan["execution"]["checkpoint_ticks"]),
            parameter_arrays=tuple((k, (v,)) for k, v in sorted(cell["parameters"].items())),
            seed_arrays=tuple((k, (v,)) for k, v in sorted(cell["seeds"].items())),
            tick_native_control=plan["execution"]["tick_native_control"],
            execution_route_sha256=self.execution_route_contract(plan).execution_route_sha256,
        )

    def estimate_resources(self, plan, requests):
        return {
            "vram_bytes_upper_bound": CUDA_BYTES if self.spec["backend"] == "cuda" else 0,
            "disk_bytes_upper_bound": DISK_BYTES,
            "wall_seconds_upper_bound": self.spec["wall_seconds"],
            "resource_estimator_id": "duet_d2_w32_bounded_panel_v1",
        }

    def readiness_reasons(self, plan, request):
        if request != self.translate_batch(plan, request.batch_id) or self.source != source_sha256():
            raise ValueError("D2 binding changed during admission")
        for item in plan["artifacts"].values():
            if file_digest(Path(item["path"])) != item["sha256"]:
                raise ValueError("D2 source drift")
        return ()

    def execute_batch(self, plan, request, context):
        from . import worker
        from .investigate import assess

        self.readiness_reasons(plan, request)
        work = context.run_root / "scratch" / "duet-d2"
        work.mkdir(parents=True, exist_ok=False)
        # Seal even failed builds, without accepting partial runtime evidence.
        try:
            def check(pid):
                if self.spec["backend"] == "cuda":
                    if self.check_gpu is None:
                        raise ValueError("Missing shared GPU admission")
                    self.check_gpu(pid)

            check(None)
            started = time.monotonic()
            result = worker.run(self.spec, work, check)
            elapsed = time.monotonic() - started
            check(None)
            if (result["source_sha256"] != self.source
                    or result["semantic_sha256"] != semantic_sha256(self.spec)
                    or result["device_buffer_bytes"] > CUDA_BYTES):
                raise ValueError("D2 worker returned an incompatible result")
            result["seconds"]["worker"] = elapsed
            self.readiness_reasons(plan, request)
            worlds = result["worlds"]
            expected = [(o, arm) for o in self.spec["origins"] for arm in self.spec["arms"]]
            if [(w["origin"], w["arm"]) for w in worlds] != expected:
                raise ValueError("Incomplete or reordered D2 assignments")
            started = time.monotonic()
            assessment = assess(self.spec, worlds)
            result["seconds"]["analysis"] = time.monotonic() - started
        finally:
            context.record_artifact(work, artifact_family="duet.d2.build_and_scratch",
                                    retention_class="R1")
        path = context.run_root / "durable" / "panel.json"
        atomic_write_json(path, dict(result=result, assessment=assessment))
        context.record_artifact(path, artifact_family="duet.d2.verified_panel",
                                retention_class="R3", audit_hold_status="active")
        cursor = self.spec["total_ticks"]
        return {
            "status": "completed",
            "metrics_rows": [{"cell_id": request.cell_ids[0], "metrics": {
                "completed": len(worlds), "logical_world_ticks": cursor * len(worlds),
            }}],
            "checkpoint": {"time_authority": "absolute_tick_v1",
                           "next_absolute_tick": cursor, "checkpoint_at_tick": cursor,
                           "checkpoint_path": str(path), "checkpoint_file_sha256": file_digest(path)},
            "result": {"panel_sha256": file_digest(path), "completed": len(worlds)},
        }


def _in_memory_checkpoints(*, plan, run_root, **_):
    from engine.campaigns.canopy_supervision_v1 import record_canopy_observability_degraded_v1

    # These are transient D2 wire snapshots. No persisted Canopy-compatible
    # aggregate can become available to a watcher, even at terminal ticks.
    return record_canopy_observability_degraded_v1(
        run_root, plan=plan, reason="D2 in-memory checkpoints have no Canopy projection"
    )


def _gateway_state():
    import os
    from importlib.util import find_spec

    if find_spec("examples.research.duet.autopilot.gateway.gpu_access") is None:
        raise ValueError("Shared CUDA admission requires the installed ERG device adapter")
    state = Path(os.environ.get("EIEL_DUET_GATEWAY_STATE", ""))
    if (not state.is_absolute() or state != state.resolve() or not state.is_dir()
            or state.stat().st_uid != os.getuid() or state.stat().st_mode & 0o077):
        raise ValueError("Set EIEL_DUET_GATEWAY_STATE to the installed private gateway state")
    return state


def _lease_and_execute(root, req):
    from engine.campaigns.execution_front_door_v1 import execute_request_v2
    from engine.campaigns.providers import ExecutionProviderRegistryV1

    providers = ExecutionProviderRegistryV1()
    provider = Provider(req)
    providers.register(provider)
    execution = execution_request(root)
    options = dict(repo_root=REPO, provider_registry=providers, canopy_start_fn=_in_memory_checkpoints)
    if req["backend"] == "cpu":
        return execute_request_v2(execution, **options)

    # The local research CLI shares the installed ERG worker's lock. Never
    # reserve owner priority, displace a worker or retry on a different device.
    import fcntl
    from ..autopilot.gateway import gpu_access
    from ..experience.cuda import backend

    state = _gateway_state()
    with gpu_access.device_lock(state, gpu_access.DEVICE_LOCK) as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(ok=False, status="wait_resource", warnings=["gpu_device_reserved"])
        reason = gpu_access.decision(state, lease_held=True)
        if reason:
            return dict(ok=False, status="wait_resource", warnings=[reason])

        device = backend._select(None)
        if device["compute_cap"] != "7.5":
            raise ValueError("D2 CUDA requires the admitted sm_75 device")
        if device["temperature.gpu"] >= backend.HOT:
            return dict(ok=False, status="wait_resource", warnings=["gpu_temperature"])
        session = backend.Session(Path("d2.so"), {"gpu": device}, 0)

        def check(pid=None):
            worker = (pid, gpu_access.start_ticks(pid)) if pid else None
            hold = gpu_access.decision(state, lease_held=True, worker=worker)
            if hold:
                raise ValueError(hold)
            sample = backend._sample(session)
            if not worker and sample["temperature.gpu"] >= backend.HOT:
                raise ValueError("D2 requires a cool device")

        provider.check_gpu = check

        return execute_request_v2(execution, **options, preflight_fn=gpu_access.preflight,
                                  before_execute_fn=check)


def _report(req, receipt, panel, commit):
    # EIMF already carries the complete columnar focal histories and genomes.
    # Avoid duplicating one genome on every tick in the report.
    result = panel["result"]
    worlds = [{k: v for k, v in row.items() if k != "history"} for row in result["worlds"]]
    compact = dict(result, worlds=worlds)
    encoded = json.dumps(dict(receipt, assessment=panel["assessment"], result=compact,
                              panel_sha256=digest(panel)), separators=(",", ":"), sort_keys=True)
    return (
        "# Duet D2 matched W32 panel\n\n## Inputs\n\n"
        f"Source {commit}. The complete request follows.\n\n```json\n"
        + json.dumps(req, sort_keys=True) + "\n```\n\n## Settings\n\n"
        f"Engineering run on {req['backend']} through ExecutionRequestV2. "
        f"{receipt['assignments']} assigned worlds, {req['total_ticks']} absolute ticks. "
        "All assigned origins and extinctions are included.\n\n## Results\n\n"
        f"```json\n{encoded}\n```\n\n## Limitations\n\n"
        "Canopy has no projection for in-memory D2 checkpoints. "
        "The T1 assessment is detached from evolution. The focal history, when "
        "requested, covers UID 1. No Qualification or intelligence claim.\n\n"
        "## Reproduction\n\nAt the pinned revision save Inputs as request.json "
        "and use `./tools/bin/eiel science run request.json --human`. "
        "For CUDA configure EIEL_DUET_GATEWAY_STATE for shared device admission.\n"
    )


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or symbolic run binding")
    return json.loads(path.read_bytes())


def _replay(req, root, receipt, body):
    """Recover a lost response from the bounded report without dispatching."""
    from .investigate import assess

    fields = body.split("\n```json\n")
    if len(fields) != 3 or json.loads(fields[1].splitlines()[0]) != req:
        raise ValueError("Report request mismatch")
    saved = json.loads(fields[2].splitlines()[0])
    if (saved["campaign_id"] != root.name or saved["status"] != "COMPLETED"
            or any(saved[k] != receipt[k] for k in (
                "execution_sha256", "semantic_sha256", "source_sha256", "source_revision"))):
        raise ValueError("D2 report binding mismatch")
    assessment = saved["assessment"]
    worlds = saved["result"]["worlds"]
    for row, assignment in zip(worlds, assessment["assignments"], strict=True):
        row["history"] = [
            dict(zip(assessment["columns"], values, strict=True),
                 genome=assessment["genomes"][str(row["origin"])])
            for values in assignment["uid1"]
        ]
    panel = dict(result=saved["result"], assessment=assessment)
    if saved.pop("panel_sha256") != digest(panel) or assess(req, worlds) != assessment:
        raise ValueError("D2 panel or EIMF replay failed")
    return saved


def _retire(root, body, commit):
    from engine.campaigns.report_only_closeout import closeout_report_only_run_v1
    from engine.campaigns.root_retirement import RootRetirementError

    # Leave 64 KiB for the single-root cleanup appendix. Never retire
    # evidence behind a report that the canonical reader cannot replay.
    if len(body.encode("utf-8")) > 960 * 1024:
        raise ValueError("D2 report exceeds the bounded replay envelope")
    # A read-only observer can still be releasing an exact reference. Never
    # retry integrity failures or change the sealed retirement authority.
    until = time.monotonic() + 30
    while True:
        try:
            return closeout_report_only_run_v1(
                report_path=root.with_suffix(".md"), report_markdown=body, roots=[root],
                source_commit=commit, run_id=root.name, apply=True,
            )["status"]
        except RootRetirementError as error:
            if "live process references block retirement" not in str(error) or time.monotonic() >= until:
                raise
            time.sleep(1)


def _complete(root, req, receipt, outcome, elapsed):
    from engine.campaigns.artifact_lifecycle import validate_artifact_disposition_manifest_v1

    run = root / "run"
    manifest = validate_artifact_disposition_manifest_v1(
        _read(run / "artifact_disposition_manifest.json"))
    panel_path = run / "durable/panel.json"
    hashes = [a["sha256"] for a in manifest["artifacts"] if a["path"] == "durable/panel.json"]
    if (manifest["summary"]["unresolved_rx_bytes"] or not manifest["inventory"]["complete"]
            or hashes != [file_digest(panel_path)]):
        raise ValueError("Incomplete or changed D2 inventory")
    receipt.update(plan_sha256=outcome["plan_sha256"], execution_started=True,
                   launchpad_request_sha256=outcome["request_sha256"],
                   launchpad_result_sha256=outcome["result_sha256"],
                   preflight_receipt_sha256=outcome["preflight_receipt_sha256"],
                   launchpad_seconds=elapsed, canopy="observability_degraded",
                   status="COMPLETED")
    panel = _read(panel_path)
    return _report(req, receipt, panel, receipt["source_revision"])


def launch(req, *, resume_root, on_start):
    import re
    import subprocess
    import uuid

    from engine.campaigns.report_only_closeout import read_report_markdown_v1
    from eiel_composition.science_request_v1_front_door import DEFAULT_SCIENCE_RUNTIME_ROOT
    from .science import inspect_request

    receipt = inspect_request(req)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    parent = DEFAULT_SCIENCE_RUNTIME_ROOT / "duet-d2"
    root = Path(resume_root) if resume_root is not None else parent / ("d2-" + uuid.uuid4().hex)
    if root.parent == Path("."):
        root = parent / root
    if (root.parent != parent or root.resolve() != root
            or not re.fullmatch("d2-[0-9a-f]{32}", root.name)):
        raise ValueError("Invalid D2 attempt root")
    spec = campaign(req, root)
    binding = dict(request=req, commit=commit, source=receipt["source_sha256"])
    receipt.update(campaign_id=root.name, source_revision=commit)
    report = root.with_suffix(".md")
    if req["backend"] == "cuda" and not report.exists():
        _gateway_state()
    if resume_root is None:
        root.mkdir(parents=True, mode=0o700, exist_ok=False)
        atomic_write_json(root / "request.json", binding)
        atomic_write_json(root / "campaign.json", spec)
    elif root.exists() and (_read(root / "request.json") != binding or _read(root / "campaign.json") != spec):
        raise ValueError("D2 request, source or bound plan changed on resume")
    elif not root.exists() and not report.is_file():
        raise ValueError("Missing D2 attempt and report")
    if on_start is not None:
        on_start(root)
    receipt.update(effects_performed=True)
    try:
        if resume_root is not None and report.exists():
            body = read_report_markdown_v1(report)
            if root.exists():
                outcome = _read(root / "run/execution_result.json")
                saved_time = json.loads(body.split("\n```json\n")[-1].splitlines()[0])["launchpad_seconds"]
                if not outcome["ok"] or _complete(root, req, receipt, outcome, saved_time) != body:
                    raise ValueError("D2 report does not match the retained panel")
        else:
            started = time.monotonic()
            outcome = _lease_and_execute(root, req)
            elapsed = time.monotonic() - started
            receipt["execution_started"] = bool(outcome.get("execution_status")) and (
                outcome.get("status", "").lower() not in ("wait_storage", "wait_resource"))
            if not outcome.get("ok"):
                reasons = outcome.get("warnings") or [outcome.get("result_class")]
                return dict(receipt, ok=False, status=outcome["status"], runtime_root=str(root),
                            error=reasons, cleanup="PRESERVED")
            body = _complete(root, req, receipt, outcome, elapsed)
        # Reconstruct the native histories and repeat the reduction *before*
        # retirement. The exact same check applies after a lost response.
        saved = _replay(req, root, receipt, body)
        receipt["execution_started"] = True
        status = _retire(root, body, commit)
    except Exception as exc:
        return dict(receipt, ok=False, status="D2_RECOVERY_REQUIRED", runtime_root=str(root),
                    error=f"{type(exc).__name__}: {exc}", cleanup="PRESERVED")
    return dict(saved, report_path=str(report), status=status, cleanup=status, ok=status == "COMPLETED")
