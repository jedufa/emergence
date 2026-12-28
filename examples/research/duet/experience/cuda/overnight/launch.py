"""Admit and supervise the frozen overnight design through EIEL campaign execution."""
import argparse
from dataclasses import replace
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[6]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vector4_provider as adapter
from engine.campaigns.contracts import ParameterContractV1
from engine.campaigns.providers import ExecutionProviderRegistryV1, ResidentBatchRequestV1
from engine.campaigns.report_only_closeout import closeout_report_only_run_v1
from engine.campaigns.tick_native_control import assert_tick_native_plan_payload_v1
if __package__:
    from . import run as science
else:
    import run as science

HERE = Path(__file__).resolve().parent
PROFILE = "duet_overnight_sm75_v1"
GIB = adapter.GIB


def profile():
    return replace(adapter.profile(), profile_id=PROFILE,
                   parameter_contracts={"hours": ParameterContractV1(
                       "hours", float, lambda x: 0 < x <= 12, "Science wall hours after rehearsal")},
                   execution_owner="duet_overnight", continuation_supported=True,
                   limitations=("Chunk recovery with the original immutable deadline.",))


def compile_plan(root, hours):
    registry = adapter.ProfileRegistryV1()
    registry.register(profile())
    files = {"science": HERE / "run.py", "admission": Path(__file__),
             "adapter": Path(adapter.__file__), "production": HERE.parent / "production.py",
             "design": root / "control/design.json",
             "private_reservations": root / "control/private-reservations.json"}
    spec = {
        "schema_version": "eiel_campaign_v1", "campaign_id": root.name,
        "description": "Frozen overnight Duet exploratory A/B/C compendium",
        "no_claims": "Unqualified engineering real use, exploratory effect estimates.",
        "world": {"base": "duet_w32_s2400"},
        "policy": {"family": "duet_ordered_memory_six"},
        "parameters": {"hours": float(hours)},
        "matrix": {"dimensions": [{"id": "origin", "values": [science.resolve(science.BASE["A"])]},
                                   {"id": "food", "values": [science.resolve(science.FIELDS[0])]}],
                   "seed_bindings": {"origin": "ecology", "food": "task"}, "expected_cells": 1},
        "execution": {
            "execution_route_identity": "tick_native_execution_route_v1",
            "backend": "cuda_resident", "total_ticks": 72000, "checkpoint_ticks": [],
            "resident_owner_span_ticks": 72000, "native_dispatch_window_ticks": 64,
            "source_window_ticks": 64, "event_window_capacity": 32768,
            "batch": {"mode": "explicit", "cells": 1},
            "budgets": {"disk_bytes": 64*GIB, "vram_bytes": 4*GIB,
                        "wall_seconds": int(hours*3600)+10800}},
        "checkpoints": {"acs_slots": 0}, "comparisons": {"reporting_parity": False},
        "artifact_lifecycle": adapter.lifecycle_profile_contract_v1(
            "SCIENCE_COMPACT", total_max_bytes=64*GIB, checkpoint_schedule=[72000],
            checkpoint_authority="absolute_tick"),
        "artifacts": {k: {"path": str(p), "sha256": adapter.file_hash(p), "kind": k}
                      for k, p in files.items()},
        "output": {"runtime_root": str(root), "chronicle_archive_enabled": False}}
    return adapter.compile_campaign(spec, registry=registry).payload()


class Provider(adapter.DuetProvider):
    provider_id = "duet_overnight"
    profile_id = PROFILE

    def execution_route_contract(self, plan, request=None):
        return adapter.ExecutionRouteContractV1(
            adapter.EXECUTION_ROUTE_CONTRACT_SCHEMA_VERSION, self.provider_id, PROFILE,
            ({"component_id": "absolute_tick_time_contract", "development_ticks": science.PREFIX,
              "challenge_span_ticks": 14400, "maximum_end_tick": 72000},
             {"component_id": "duet_vector4", "source": adapter.SOURCE,
              "arch": "sm_75", "adapter": adapter.file_hash(Path(__file__))}),
            ("cold_start", "first_tick", "ordinary_birth", "terminal_settlement"))

    def translate_batch(self, plan, batch_id):
        batch, = plan["physical_batches"]
        cell, = plan["cells"]
        if batch_id != batch["batch_id"] or plan["resolved_profile"] != PROFILE:
            raise ValueError("overnight request drift")
        return ResidentBatchRequestV1(
            profile_id=PROFILE, batch_id=batch_id, cell_ids=(cell["cell_id"],),
            checkpoint_milestones=(), total_ticks=72000,
            parameter_arrays=tuple((k, (v,)) for k,v in sorted(cell["parameters"].items())),
            seed_arrays=tuple((k, (v,)) for k,v in sorted(cell["seeds"].items())),
            tick_native_control=plan["execution"]["tick_native_control"],
            execution_route_sha256=self.execution_route_contract(plan).execution_route_sha256)

    def estimate_resources(self, plan, requests):
        return {"vram_bytes_upper_bound": 4*GIB, "disk_bytes_upper_bound": 64*GIB,
                "wall_seconds_upper_bound": plan["execution"]["budgets"]["wall_seconds"],
                "resource_estimator_id": "duet_overnight_bounded_v1"}

    def execute_batch(self, plan, request, context):
        self.readiness_reasons(plan, request)
        if request != self.translate_batch(plan, request.batch_id):
            raise ValueError("overnight request changed")
        for a in plan["artifacts"].values():
            if adapter.file_hash(Path(a["path"])) != a["sha256"]:
                raise ValueError("changed frozen input")
        source = context.run_root / "durable/overnight"
        cmd = [sys.executable, "-BS", str(HERE/"run.py"), "--root", str(source),
               "--hours", str(plan["cells"][0]["parameters"]["hours"]), "--device", "0"]
        if (source/"manifest.json").exists():
            cmd.append("--resume")
        os.environ["DUET_PRIVATE_RESERVATIONS"] = str(context.run_root/"control/private-reservations.json")
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: (source/"STOP").touch())
        with subprocess.Popen(cmd) as child:
            while child.poll() is None:
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        context.storage_guard.enforce(
                            stage="overnight", pre_admission_reclaimer=adapter.reclaim_before_storage_wait_v1)
                        if time.monotonic() >= self.deadline:
                            raise TimeoutError("outer rehearsal and drain budget expired")
                    except BaseException:
                        (source/"STOP").touch()
                        child.wait(timeout=7200)
                        raise
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, cmd)
        status = science.read(source/"status.json")
        summary = science.read(source/"summary.json")
        terminal = status["state"] in ("budget-ended", "exited")
        if terminal:
            summary = json.loads(subprocess.check_output(
                [sys.executable, "-BS", str(HERE/"run.py"), "--root", str(source), "--audit"]))
        receipt = context.run_root/"control/overnight-result.json"
        adapter.atomic_write_json(receipt, {"state": status, "summary": summary})
        # The provider publishes an exact immutable inventory at this boundary.
        # Paused runs keep their recovery inputs until continuation or closeout.
        if terminal:
            context.record_artifact(source, artifact_family="duet.overnight",
                                    retention_class="R3", audit_hold_status="active")
        cursor = 72000 if terminal else 0
        return {"status": "completed" if terminal else "interrupted",
                "metrics_rows": [{"cell_id": request.cell_ids[0], "metrics": {
                    "completed": summary["committed_rows"],
                    "logical_world_ticks": summary["logical_ticks"],
                    "physical_world_ticks": summary["physical_ticks"]}}],
                "checkpoint": {"time_authority": "absolute_tick_v1",
                               "next_absolute_tick": cursor, "checkpoint_at_tick": cursor,
                               "checkpoint_path": str(receipt),
                               "checkpoint_file_sha256": adapter.file_hash(receipt)}}

    def resume_batch(self, plan, request, checkpoint, context):
        if adapter.file_hash(Path(checkpoint["checkpoint_path"])) != checkpoint["checkpoint_file_sha256"]:
            raise ValueError("changed overnight recovery receipt")
        return self.execute_batch(plan, request, context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--hours", type=float, default=12)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if root.is_relative_to(science.amend.REPO):
        raise ValueError("keep private campaign roots outside the checkout")
    reservations = os.environ.get("DUET_PRIVATE_RESERVATIONS")
    if not reservations:
        raise ValueError("set DUET_PRIVATE_RESERVATIONS to the local audited identifier inventory")
    inventory = science.amend.read(Path(reservations))
    if args.prepare:
        science.reserve_check(inventory)
        root.mkdir(parents=True, mode=0o700, exist_ok=False)
        (root/"control").mkdir()
        (root/"control/private-reservations.json").write_bytes(science.amend.encode(inventory) + b"\n")
        adapter.atomic_write_json(root/"control/design.json", science.freeze())
        plan = compile_plan(root, args.hours)
        assert_tick_native_plan_payload_v1(plan)
        adapter.atomic_write_json(root/"execution_plan.json", plan)
        print("Prepared", root/"execution_plan.json")
        return
    plan = science.read(root/"execution_plan.json")
    frozen = (root/"control/private-reservations.json").read_bytes()
    if frozen != science.amend.encode(inventory) + b"\n":
        raise ValueError("current reservation inventory changed since preparation")
    science.reserve_check(inventory)
    science.require_design(root/"control/design.json")
    if os.environ.get("CXX") != "g++-13" or subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=adapter.HERE.parents[4], text=True):
        raise ValueError("execution requires CXX=g++-13 and a clean checkout")
    providers = ExecutionProviderRegistryV1()
    providers.register(Provider(time.monotonic()+plan["execution"]["budgets"]["wall_seconds"], 0))
    receipt = adapter.preflight_campaign(plan, profile=profile(), provider_registry=providers,
                                        enforce_storage_admission=True, engineering_mode=True)
    adapter.atomic_write_json(root/"preflight_receipt.json", receipt)
    if not receipt["ready_for_execution"] or receipt["execution_authority_scope"] != adapter.SCOPE:
        raise RuntimeError(f"overnight admission failed: {receipt['reasons']}")
    result = adapter.execute_campaign(plan, run_root=root, provider_registry=providers,
                                     execution_scope=adapter.SCOPE)
    if not result["ok"]:
        raise RuntimeError(f"overnight preserved for continuation: {result['status']}")
    source = root/"durable/overnight"
    summary = science.read(source/"summary.json")
    manifest = science.read(source/"manifest.json")
    stages = {str(p.relative_to(source)): science.read(p)
              for p in sorted(source.glob("wave-*/*/report.json"))}
    rehearsal = science.verify(source/"rehearsal/run")
    commit = manifest["commit"]
    report = root.parent/(root.name+".md")
    text = "\n".join([
        "# Duet overnight science", "", "## Inputs", "",
        "Frozen A14/A28/A57/B/C compendium. All assigned losses enter the denominator.",
        "", "## Settings", "", "```json", json.dumps(manifest, indent=2), "```",
        "", "## Results", "", "```json", json.dumps({"summary": summary, "stage_reports": stages, "rehearsal": rehearsal}, indent=2), "```",
        "", "## Limitations", "",
        "Exploratory effects in the native two-phase energy-only model. Complete stages "
        "contribute pooled effects. Partial founders remain excluded. This route is unqualified.",
        "", "## Reproduction", "", f"Use source {commit}, CXX=g++-13, CUDA 12.4, sm_75, K=64. "
        "Regenerate cases(wave, stage) from the frozen design above. Select a fresh root. "
        "Use launch.py --prepare then --execute. Runtime and stage coverage depend on the machine.",
        ""])
    print(closeout_report_only_run_v1(report_path=report, report_markdown=text, roots=[root],
                                     source_commit=commit, run_id=root.name, apply=True)["status"], report)


if __name__ == "__main__":
    main()
