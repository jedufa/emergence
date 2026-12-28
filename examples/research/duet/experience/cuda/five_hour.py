"""Launch the bounded Duet panel sequence via the opt-in EIEL campaign registry."""

import argparse
from datetime import datetime, timezone
from itertools import chain
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from engine.campaigns.artifact_lifecycle import RunStorageGuard
from engine.campaigns.orchestration import atomic_write_json
from engine.campaigns.report_only_closeout import closeout_report_only_run_v1
from engine.campaigns.tick_native_control import assert_tick_native_plan_payload_v1

import mission
from five_hour_analysis import reduce_panel
from five_hour_plan import COHORT_SIZES, PILOT_FOUNDERS, assignments, audited_keys
from vector4_provider import HERE, SOURCE, WIDTH, compile_panel, dispatch, file_hash, rehearsal_rows

REPO = HERE.parents[4]
STUDY = "duet-copied-signs-20261228"
BASE = Path.home() / ".local/share/emergence"
REPORTS = Path.home() / ".local/share/emergence/reports"


def command(*args):
    return subprocess.check_output(args, cwd=REPO, text=True).strip()


def prepare(root, stage, rows, seconds):
    path = root / stage / "control" / "assignments.txt"
    path.parent.mkdir(parents=True)
    mission.save(path, rows)
    plan = compile_panel(root / stage, stage, path, seconds)
    assert_tick_native_plan_payload_v1(plan)
    atomic_write_json(path.parent / "frozen-plan.json", plan)
    return plan


def capacity(root, pilot, remaining):
    records = [
        json.loads(p.read_bytes())
        for p in sorted(
            (root / "calibration/durable/vector4/run/chunks").glob("[0-9]*/receipt.json")
        )
    ]
    if [r["count"] for r in records] != [WIDTH, WIDTH, 18]:
        raise ValueError("unexpected calibration layout")
    # Include the 18 known long-lived worlds only in the tail bound.
    longest = max(r["seconds"] for r in records)
    normal = records[:2]
    slowest_rate = min(r["last"]["physical_ticks"] / r["seconds"] for r in normal)
    projected_batch = max(r["last"]["physical_ticks"] for r in normal) / slowest_rate
    startup = max(0, pilot["seconds"] - pilot["batch_seconds"])
    drain = math.ceil(max(60, 2 * longest))
    forecasts = {}
    selected = None
    for tier in ("full", "medium", "small"):
        count = sum(COHORT_SIZES[tier]) * 28
        forecasts[tier] = 2 * startup + math.ceil(count / WIDTH) * projected_batch + drain
        if selected is None and forecasts[tier] <= remaining * 0.75:
            selected = tier
    return {
        "selected": selected,
        "drain": drain,
        "forecasts_s": forecasts,
        "remaining_s": remaining,
        "pilot_physical_ticks_per_s": slowest_rate,
    }


def report_text(run_id, commit, evidence):
    lines = [
        "# Duet signed-copy survival study",
        "",
        "## Inputs",
        "",
        "Does copying incoming signs increase survival or reliance on an older energy reading?",
        f"Assignment namespace `{STUDY}`. The pinned generator checks the public protocol ledger,",
        "scheduled keys, recognized table columns, CPU template keys and earlier GPU ranges.",
        "The first 512 origins calibrate timing. Primary and replication use disjoint streams.",
        "",
        "## Settings",
        "",
        f"Clean source `{commit}`, vector4 source ID `{SOURCE}`, sm_75, K=64.",
        "W32 S2400, 256 founders, six rows, development [0, 57600), challenge [57600, 72000).",
        "Each founder has four food keys shared by modes 0 blank, 1 copy and 2 fresh signs.",
        "Law 0 throughout. Intervention 0 is intact, 4 replaces the third reading with the",
        "second for scoring, and 2 withdraws third-row marks in copy. Chunk-level recovery",
        "restarts each unfinished world at tick zero. There are no resumable mid-world states.",
        "",
        "## Results",
        "",
        "The 512-row hardware rehearsal passed the restart and all 18 historical controls.",
        "The pilot and its historical tail are excluded from both scientific cohorts.",
        "",
    ]
    if evidence["capacity"]["selected"] is None:
        lines.append("Calibration finished. The smallest cohort exceeded the admission budget.")
    else:
        for name in ("primary", "replication"):
            result = evidence[name]["analysis"]
            lines.extend([f"### {name.title()} · {result['founders']:,} founders", ""])
            for row in result["contrasts"]:
                lo, hi = row["bootstrap_95_pp"]
                lines.append(
                    f"- {row['contrast']} was {row['estimate_pp']:.4f} percentage points "
                    f"(95% interval {lo:.4f} to {hi:.4f}, Holm p = {row['holm_p']:.5g})."
                )
            lines.append("")
    lines.extend(
        [
            "Founder-level differences include early extinction as zero. Each interval uses",
            "20,000 paired founder resamples with seed 20261228. Two-sided normal tests use",
            "founder-level standard errors and Holm adjustment within cohort. Degenerate",
            "contrasts receive p = 1. Effects of interest are 0.5 and 1 percentage point.",
            "Calibration precision estimates use the pilot standard deviations.",
            "",
            "### Run and audit details",
            "",
            "```json",
            json.dumps(evidence, indent=2, sort_keys=True),
            "```",
            "",
            "## Limitations",
            "",
            "This is unqualified engineering real use. Food keys sample one model.",
            "Earlier private archive-only keys are outside the public reservation audit.",
            "Timing and binary hashes depend on the machine. Run-specific raw rows expire",
            "after report verification. The results describe survival and intervention effects.",
            "They cannot establish adaptive reasoning or effects outside these environments.",
            "",
            "## Reproduction",
            "",
            "Use a fresh checkout of the recorded commit with the approved Python environment,",
            "NumPy, CUDA toolkit and g++-13 on an idle sm_75 device. Use a fresh run identifier.",
            "The script regenerates the assignments, runs the hardware rehearsal and pilot,",
            "selects a tier by timing, and verifies all results. Use the recorded tier as the",
            "maximum to reproduce the panel when capacity permits. Check assignment digests",
            "and identical fork fingerprints within each mode. The controller checks all",
            "18 archived rows byte for byte. World-state checkpoint export is unavailable.",
            "",
            "```bash",
            f"git checkout --detach {commit}",
            f"CXX=g++-13 ./tools/bin/emergence-python -Bu {Path(__file__).relative_to(REPO)} "
            f"--id {run_id}-repeat --max-tier {evidence['capacity']['selected'] or 'full'}",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run(run_id, max_tier):
    start = time.monotonic()
    if not re.fullmatch(r"duet-[a-z0-9-]{1,60}", run_id):
        raise ValueError("use a fresh lowercase duet- identifier")
    commit = command("git", "rev-parse", "HEAD")
    if command("git", "status", "--porcelain") or os.environ.get("CXX") != "g++-13":
        raise RuntimeError("require the clean committed worktree and CXX=g++-13")
    report = REPORTS / (run_id + ".md")
    if report.exists():
        raise FileExistsError(report)
    root = BASE / run_id
    root.mkdir(mode=0o700, parents=True)
    print(f"{run_id} started at {datetime.now(timezone.utc).isoformat()} on {commit}", flush=True)
    evidence = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "compiler": command("g++-13", "--version").splitlines()[0],
        "nvcc": command("nvcc", "--version").splitlines()[-1],
        "python": sys.version,
        "numpy": np.__version__,
        "width": WIDTH,
    }
    keys = audited_keys(STUDY)
    plans = {}

    def execute(stage, end, drain=0):
        plan = plans[stage]
        record = dispatch(plan, end, drain)
        record["plan_sha256"] = plan["plan_sha256"]
        record["lifecycle_sha256"] = plan["artifact_lifecycle"]["contract_sha256"]
        record["wall_budget_s"] = plan["execution"]["budgets"]["wall_seconds"]
        record["disposition_sha256"] = file_hash(
            root / stage / "artifact_disposition_manifest.json"
        )
        evidence[stage] = record

    plans["rehearsal"] = prepare(root, "rehearsal", rehearsal_rows(), 3600)
    execute("rehearsal", start + 3600)
    tail = [" ".join(row.split()[:7]) for row in mission.historical()]
    rows = chain(assignments(iter(keys["calibration"]), PILOT_FOUNDERS), tail)
    plans["calibration"] = prepare(root, "calibration", rows, 5100)
    execute("calibration", start + 5100)
    science_end = start + 16200
    pilot = evidence["calibration"]
    pilot["analysis"] = reduce_panel(root / "calibration", PILOT_FOUNDERS, calibration=True)
    choice = capacity(root, pilot, science_end - time.monotonic())
    tier = choice["selected"]
    if tier and COHORT_SIZES[tier] > COHORT_SIZES[max_tier]:
        choice["selected"] = tier = max_tier
    print("Capacity selection", json.dumps(choice), flush=True)
    evidence["capacity"] = choice
    if tier:
        stages = dict(zip(("primary", "replication"), COHORT_SIZES[tier]))
        for name, n in stages.items():
            plans[name] = prepare(
                root,
                name,
                assignments(iter(keys[name]), n),
                math.ceil(science_end - time.monotonic()),
            )
        print("Both cohorts frozen", {k: plans[k]["plan_sha256"] for k in stages}, flush=True)
        for name in stages:
            execute(name, science_end, choice["drain"])
        for name, n in stages.items():
            evidence[name]["pilot_half_widths_pp"] = [
                1.96 * sd / math.sqrt(n) for sd in pilot["analysis"]["sd_pp"]
            ]
            evidence[name]["analysis"] = reduce_panel(root / name, n)

    if command("git", "rev-parse", "HEAD") != commit or command("git", "status", "--porcelain"):
        raise RuntimeError("source changed, preserving records for review")
    evidence["seconds_before_closeout"] = time.monotonic() - start
    # Each stage has its own lifecycle, with run-local queue and lock files
    # shared by the four stages under this exclusively allocated parent.
    management = {
        root / name
        for name in (
            ".eiel-lifecycle-transactions",
            ".eiel-lifecycle-pending",
            ".eiel-storage-reservations",
        )
    }
    if set(root.iterdir()) - management != {root / stage for stage in plans}:
        raise ValueError("unexpected run entries at closeout")
    for stage in plans:
        manifest = root / stage / "artifact_disposition_manifest.json"
        if (
            RunStorageGuard.run_root_is_reserved(root / stage)
            or file_hash(manifest) != evidence[stage]["disposition_sha256"]
        ):
            raise RuntimeError(f"unresolved lifecycle for {stage}")
    result = closeout_report_only_run_v1(
        report_path=report,
        report_markdown=report_text(run_id, commit, evidence),
        roots=[root],
        source_commit=commit,
        run_id=run_id,
        apply=True,
    )
    print(result["status"], report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True)
    parser.add_argument(
        "--max-tier",
        choices=COHORT_SIZES,
        help="replay the original fixed signed-copy panel",
    )
    parser.add_argument(
        "--until",
        type=datetime.fromisoformat,
        help="absolute campaign deadline with timezone, default five hours from launch",
    )
    args = parser.parse_args()
    if args.max_tier:
        if args.until:
            parser.error("--until applies to the budgeted campaign")
        run(args.id, args.max_tier)
    else:
        if args.until and args.until.tzinfo is None:
            parser.error("--until requires an explicit timezone")
        from budget_campaign import run_budget

        run_budget(args.id, args.until)
