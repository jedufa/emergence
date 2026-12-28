"""Opt-in campaign provider for one frozen Duet assignment panel per cell."""

from hashlib import file_digest
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

from engine.campaigns.artifact_lifecycle import lifecycle_profile_contract_v1
from engine.campaigns.compiler import compile_campaign
from engine.campaigns.contracts import (
    ExecutionRouteContractV1,
)
from engine.campaigns.orchestration import atomic_write_json, execute_campaign
from engine.campaigns.preflight import preflight_campaign
from engine.campaigns.providers import ExecutionProviderRegistryV1, ResidentBatchRequestV1
from engine.campaigns.qualification import EXECUTION_ROUTE_CONTRACT_SCHEMA_VERSION
from engine.campaigns.registry import (
    DUET_VECTOR4_PROFILE_ID as PROFILE,
    DUET_VECTOR4_SOURCE_SHA256 as SOURCE,
    duet_vector4_profile_registry_v1,
    duet_vector4_profile_v1 as profile,
)
from engine.campaigns.storage_reclamation import reclaim_before_storage_wait_v1

import mission
import production

HERE = Path(__file__).resolve().parent
GIB = 1024**3
WIDTH = 28 * 256
HORIZON = 72000
SCOPE = "engineering_unqualified_real_use"


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rehearsal_rows():
    return [" ".join(row.split()[:7]) for row in mission.historical()] + list(
        mission.panel(38, True)
    )


def panel_spec(root, stage, path, seconds):
    rows = production.read_plan(path)
    if stage == "rehearsal" and rows != rehearsal_rows():
        raise ValueError("unexpected rehearsal inputs")
    if any(not row.endswith(" 57600 14400") for row in rows):
        raise ValueError("Duet requires the frozen S2400 horizons")
    # The first pair identifies the panel. Its entire ordered assignment vector
    # (including all other ecology and task keys) is a hash-bound input artifact.
    first = rows[0].split()
    files = {
        "assignments": path,
        "adapter": Path(__file__).resolve(),
        "launcher": HERE / "production.py",
        "generator": HERE / "five_hour_plan.py",
        "analysis": HERE / "five_hour_analysis.py",
        "study": HERE / "five_hour.py",
    }
    if stage == "followup":
        files.update(
            budget_manifest=HERE / "budget_manifest.py",
            scheduler=HERE / "budget_campaign.py",
        )
    return {
        "schema_version": "eiel_campaign_v1",
        "campaign_id": root.parent.name + "-" + stage,
        "description": "Duet W32 ordered memory, paired survival",
        "no_claims": "Unqualified Duet real use, scoped to the sampled fields.",
        "world": {"base": "duet_w32_s2400"},
        "policy": {"family": "duet_ordered_memory_six"},
        "parameters": {"stage": stage, "assignments": len(rows)},
        "matrix": {
            "dimensions": [
                {"id": "origin", "values": [int(first[0])]},
                {"id": "food", "values": [int(first[4])]},
            ],
            "seed_bindings": {"origin": "ecology", "food": "task"},
            "expected_cells": 1,
        },
        "execution": {
            "execution_route_identity": "tick_native_execution_route_v1",
            "backend": "cuda_resident",
            "total_ticks": HORIZON,
            "checkpoint_ticks": [],
            "resident_owner_span_ticks": HORIZON,
            "native_dispatch_window_ticks": production.K,
            "source_window_ticks": production.K,
            "event_window_capacity": 512 * production.K,
            "batch": {"mode": "explicit", "cells": 1},
            "budgets": {"disk_bytes": 4 * GIB, "vram_bytes": 4 * GIB, "wall_seconds": seconds},
        },
        "checkpoints": {"acs_slots": 0},
        "comparisons": {"reporting_parity": False},
        "artifact_lifecycle": lifecycle_profile_contract_v1(
            "SCIENCE_COMPACT",
            total_max_bytes=4 * GIB,
            checkpoint_schedule=[HORIZON],
            checkpoint_authority="absolute_tick",
        ),
        "artifacts": {
            name: {"path": str(file), "sha256": file_hash(file), "kind": name}
            for name, file in files.items()
        },
        "output": {"runtime_root": str(root), "chronicle_archive_enabled": False},
    }


def compile_panel(root, stage, path, seconds):
    return compile_campaign(
        panel_spec(root, stage, path, seconds),
        registry=duet_vector4_profile_registry_v1(),
    ).payload()


class DuetProvider:
    provider_id = "duet_vector4"
    profile_id = PROFILE

    def __init__(self, deadline, drain, *, boundary_guard=None, max_width=WIDTH):
        self.deadline = deadline
        self.drain = drain
        self.boundary_guard = boundary_guard
        if type(max_width) is not int or not 1 <= max_width <= WIDTH:
            raise ValueError("invalid native batch width")
        self.max_width = max_width

    def execution_route_contract(self, plan, request=None):
        return ExecutionRouteContractV1(
            EXECUTION_ROUTE_CONTRACT_SCHEMA_VERSION,
            self.provider_id,
            self.profile_id,
            (
                {"component_id": "absolute_tick_time_contract", "fork": 57600, "end": HORIZON},
                {
                    "component_id": "duet_vector4",
                    "source": SOURCE,
                    "arch": "sm_75",
                    "adapter": file_hash(Path(__file__)),
                    "k": production.K,
                    "width": self.max_width,
                },
            ),
            # One panel per physical campaign batch. The Duet controller checks
            # alternate internal launch partitions in its own startup controls.
            ("cold_start", "first_tick", "ordinary_birth", "terminal_settlement"),
        )

    def translate_batch(self, plan, batch_id):
        (batch,) = plan["physical_batches"]
        (cell,) = plan["cells"]
        if (
            batch_id != batch["batch_id"]
            or tuple(batch["cell_ids"]) != (cell["cell_id"],)
            or plan["resolved_profile"] != PROFILE
            or plan["execution"]["total_ticks"] != HORIZON
        ):
            raise ValueError("unexpected Duet panel binding")
        return ResidentBatchRequestV1(
            profile_id=PROFILE,
            batch_id=batch_id,
            cell_ids=(cell["cell_id"],),
            checkpoint_milestones=(),
            total_ticks=HORIZON,
            parameter_arrays=tuple((k, (v,)) for k, v in sorted(cell["parameters"].items())),
            seed_arrays=tuple((k, (v,)) for k, v in sorted(cell["seeds"].items())),
            tick_native_control=plan["execution"]["tick_native_control"],
            execution_route_sha256=self.execution_route_contract(plan).execution_route_sha256,
        )

    def estimate_resources(self, plan, requests):
        # The controller caps explicit device allocations at 2304 MiB.
        # Allow another 1792 MiB for CUDA context and baseline startup controls.
        return {
            "vram_bytes_upper_bound": 4 * GIB,
            "disk_bytes_upper_bound": 2 * GIB,
            "wall_seconds_upper_bound": plan["execution"]["budgets"]["wall_seconds"],
            "resource_estimator_id": "duet_vector4_bounded_panel_v1",
        }

    def readiness_reasons(self, plan, request):
        if production.source_id() != SOURCE or production.SUPPORTED_ARCH != "sm_75":
            raise ValueError("vector4 source or architecture drift")
        if production.reference._select(None)["compute_cap"] != "7.5":
            raise ValueError("Duet vector4 requires compute capability 7.5")
        if time.monotonic() + self.drain >= self.deadline:
            raise TimeoutError("insufficient time for another Duet batch")
        return ()

    def execute_batch(self, plan, request, context):
        self.readiness_reasons(plan, request)
        if self.translate_batch(plan, request.batch_id) != request:
            raise ValueError("Duet request drift")
        for artifact in plan["artifacts"].values():
            if file_hash(Path(artifact["path"])) != artifact["sha256"]:
                raise ValueError("Duet input changed after preflight")
        panel = plan["artifacts"]["assignments"]
        rows = Path(panel["path"])
        parameters = plan["cells"][0]["parameters"]
        stage = parameters["stage"]
        destination = context.run_root / "durable" / "vector4"
        run = destination / "run"
        prefix = [sys.executable, "-uBS", HERE / "production.py"]
        cmd = [*prefix, "--root", run, "--plan", rows, "--max-width", str(self.max_width)]
        if stage == "rehearsal":
            cmd = [*prefix, "rehearse", "--root", destination]
        if self.boundary_guard is not None:
            self.boundary_guard(run, None)
        print(f"{stage} starting vector4, {parameters['assignments']} assignments", flush=True)
        start = time.monotonic()
        with subprocess.Popen(cmd, start_new_session=self.boundary_guard is not None) as child:
            try:
                stopping = False
                while child.poll() is None:
                    if self.boundary_guard is not None:
                        self.boundary_guard(run, child.pid)
                    remaining = self.deadline - time.monotonic()
                    if remaining <= 0:
                        if self.boundary_guard is not None:
                            # Only this invocation's process group owns this GPU attempt.
                            try:
                                os.killpg(child.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                        raise TimeoutError("Duet stage budget expired")
                    if remaining <= self.drain and not stopping:
                        child.terminate()  # The controller drains its current batch.
                        stopping = True
                    try:
                        child.wait(timeout=min(1 if self.boundary_guard else 20, remaining))
                    except subprocess.TimeoutExpired:
                        context.storage_guard.enforce(
                            stage="duet_" + stage,
                            pre_admission_reclaimer=reclaim_before_storage_wait_v1,
                        )
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, cmd)
            finally:
                if child.poll() is None:
                    child.terminate()
        elapsed = time.monotonic() - start
        summary = json.loads(subprocess.check_output([*prefix, "--root", run, "--verify"]))
        if (
            summary["total"] != parameters["assignments"]
            or summary["runner"] != "vector4"
            or file_hash(run / "inputs/plan.txt") != panel["sha256"]
        ):
            raise ValueError("Duet saved assignment identity or count mismatch")
        complete = summary["completed"] == summary["total"]
        if stage == "rehearsal" and (not complete or summary["batches"] < 2):
            raise ValueError("incomplete hardware rehearsal")
        launches = []
        for path in sorted(run.glob("launch-*.json")):
            meta = json.loads(path.read_bytes())["backend"]
            if (
                path.stem != "launch-" + file_hash(path)
                or meta["runner"] != "vector4"
                or meta["arch"] != "sm_75"
                or meta["simulation"] != "cuda-only"
                or meta["k"] != production.K
                or meta["cap_mib"] != production.CAP_MIB
                or [item["stage"] for item in meta["startup_checks"]]
                != ["one-tick", "forward", "reverse", "archive-18"]
                or len(meta["binaries"]["vector4"]) != 64
            ):
                raise ValueError("unexpected Duet launch identity")
            launches.append(
                {
                    "binary": meta["binaries"]["vector4"],
                    "k": meta["k"],
                    "width": meta["width"],
                    "gpu": meta["gpu"]["name"],
                    "driver": meta["gpu"]["driver_version"],
                }
            )
        if not launches:
            raise ValueError("missing Duet launch metadata")
        result = {
            key: summary[key]
            for key in (
                "runner",
                "completed",
                "total",
                "batches",
                "batch_seconds",
                "physical_world_ticks",
                "logical_world_ticks",
            )
        }
        result.update(
            launches=launches, arch="sm_75", seconds=elapsed, assignments_sha256=panel["sha256"]
        )
        # A committed panel prefix is the recovery unit. Every unfinished
        # assignment restarts from absolute tick zero on the same saved plan.
        cursor = HORIZON if complete else 0
        receipt = context.run_root / "control" / f"panel-receipt-{summary['completed']}.json"
        atomic_write_json(receipt, result)
        checkpoint = {
            "time_authority": "absolute_tick_v1",
            "next_absolute_tick": cursor,
            "checkpoint_at_tick": cursor,
            "checkpoint_path": str(receipt),
            "checkpoint_file_sha256": file_hash(receipt),
            "assignments_sha256": panel["sha256"],
            "completed_rows": summary["completed"],
        }
        # Seal immutable chunks independently so a paused panel can extend its
        # inventory without reclassifying the same bytes under a parent tree.
        for path in sorted((run / "chunks").glob("[0-9]*")):
            context.record_artifact(
                path,
                artifact_family="duet.committed_chunk",
                retention_class="R3",
                audit_hold_status="active",
            )
        if complete:
            for path in sorted(run.iterdir()):
                if path.name == "chunks":
                    continue
                if path.name not in {".lock", "inputs", "status.json"} and not path.match(
                    "launch-*.json"
                ):
                    raise ValueError(f"unresolved controller artifact {path.name}")
                context.record_artifact(
                    path,
                    artifact_family="duet.controller",
                    retention_class="R5",
                    audit_hold_status="active",
                )
            if stage == "rehearsal":
                context.record_artifact(
                    destination / "dry.txt",
                    artifact_family="duet.rehearsal",
                    retention_class="R5",
                    audit_hold_status="active",
                )
        print(f"{stage} verified {summary['completed']}/{summary['total']}", flush=True)
        metrics = {
            key: summary[key]
            for key in ("completed", "logical_world_ticks", "physical_world_ticks")
        }
        return {
            "status": "completed" if complete else "interrupted",
            "metrics_rows": [{"cell_id": request.cell_ids[0], "metrics": metrics}],
            "result": result,
            "checkpoint": checkpoint,
        }

    def resume_batch(self, plan, request, checkpoint, context):
        if (
            checkpoint["assignments_sha256"] != plan["artifacts"]["assignments"]["sha256"]
            or file_hash(Path(checkpoint["checkpoint_path"]))
            != checkpoint["checkpoint_file_sha256"]
            or checkpoint["next_absolute_tick"] != 0
        ):
            raise ValueError("invalid Duet continuation boundary")
        return self.execute_batch(plan, request, context)


def admit(plan, deadline, drain=0):
    providers = ExecutionProviderRegistryV1()
    providers.register(DuetProvider(deadline, drain))
    receipt = preflight_campaign(
        plan,
        profile=profile(),
        provider_registry=providers,
        enforce_storage_admission=True,
        engineering_mode=True,
    )
    root = Path(plan["output"]["runtime_root"])
    atomic_write_json(root / "execution_plan.json", plan)
    atomic_write_json(root / "preflight_receipt.json", receipt)
    if not receipt["ready_for_execution"] or receipt["execution_authority_scope"] != SCOPE:
        raise RuntimeError(
            f"preflight failed: {receipt['reasons']} {receipt['execution_authority_reasons']}"
        )
    return providers


def dispatch(plan, deadline, drain=0):
    root = Path(plan["output"]["runtime_root"])
    providers = admit(plan, deadline, drain)
    result = execute_campaign(
        plan, run_root=root, provider_registry=providers, execution_scope=SCOPE
    )
    if not result["ok"]:
        raise RuntimeError(f"campaign preserved for continuation: {result['status']}")
    manifest = json.loads((root / "artifact_disposition_manifest.json").read_bytes())
    if manifest["summary"]["unresolved_rx_bytes"] or not manifest["inventory"]["complete"]:
        raise ValueError("incomplete Duet disposition")
    count = plan["cells"][0]["parameters"]["assignments"]
    return json.loads((root / "control" / f"panel-receipt-{count}.json").read_bytes())
