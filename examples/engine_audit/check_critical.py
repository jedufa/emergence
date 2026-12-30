"""Small public CPU examples for three historical audit findings.

Run twice with Python 3.11+ on Linux and a trusted full Emergence clone:
  python3 -IBS check_critical.py --root . --revision before
  python3 -IBS check_critical.py --root . --revision after

Imports only the listed Python files via temporary namespace packages after
verifying their combined digest. Does not launch a simulation, run CUDA,
execute cleanup, or open checkpoints. These public commits differ from the
original private audit revisions. Exit 0 means the examples matched predictions.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

REVISIONS = {
    "before": ("286085064fa74be9385f2352a5de14bbede867b2",
               "65f9c3235a7f5c92396c3616b32c815b9877941e87490aeb3e359299bfbcde38"),
    "after": ("c7528808e907f85f4ba63c9e5ef6121244fda98a",
              "bdc50f5f669da560641d6af6ba62de578c14451b0996298896f116965a609444"),
}
FILES = """
eiel_composition/science_run_report.py
emergence_contracts/canonical.py
emergence_contracts/errors.py
emergence_contracts/exact_natural_source_state.py
emergence_contracts/ids.py
engine/campaigns/artifact_lifecycle.py
engine/campaigns/canonical.py
engine/campaigns/canopy_supervision_v1.py
engine/campaigns/report_only_closeout.py
engine/campaigns/root_retirement.py
engine/campaigns/storage_availability.py
engine/perf/cuda_full_evolution_v2/workhorse/native/full_evolution_workhorse_v2.cu
engine/runtime_roots.py
""".split()


def sources(root, dest, revision, expected):
    digest = sha256()
    for name in sorted(FILES):
        data = subprocess.check_output(
            ["git", "--no-replace-objects", "show", f"{revision}:{name}"], cwd=root)
        digest.update(name.encode() + b"\0" + sha256(data).digest())
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if digest.hexdigest() != expected:
        raise SystemExit("Unexpected source digest. No project modules imported.")
    sys.path.insert(0, str(dest))


def mutation(before):
    # Manual model of the ordinary branch of full_evolution_workhorse_v2.cu
    # (before 1251-1267, after 1294-1318). Fixtures and science effects off.
    # Only the low 16 bits and the low five bits of the upper word can matter.
    for threshold in (8191, 8192, 8193):
        selected = range(0, 65536, 8) if before and threshold == 8192 else range(threshold)
        loci = {((hi << 16 | lo) >> (0 if before else 16)) % 32
                for lo in selected for hi in range(32)}
        print(f"DEF-002 CPU model, threshold {threshold}: {len(loci)}/32 reachable",
              sorted(loci) if len(loci) < 32 else "")
        if loci != set(range(0, 32, 8 if before and threshold == 8192 else 1)):
            raise SystemExit("Unexpected mutation model result")


def traits(before):
    from emergence_contracts import exact_natural_source_state as state

    def genome(index, value):
        alleles = [0] * 32
        alleles[index] = value
        return bytes(224) + struct.pack("<32h", *alleles)

    for version in ([1] if before else [1, 2]):
        project = getattr(state, f"tracked_genotype_state_id_v{version}")

        def key(index, value, locus=0):
            return project(genome(index, value), policy_loci=[], trait_loci=[locus])

        changed = sum(key(16+i, 1, i) != key(16+i, 0, i) for i in range(16))
        signed = key(0, -1) != key(0, 255)
        stable = key(8, 1) == key(8, 0)
        print(f"DEF-004 Python v{version}: detected {changed}/16 haplotype-1 edits,"
              f" distinguishes -1 vs 255={signed}, ignores unrelated locus 8={stable}")
        if (changed, signed, stable) != ((0, False, False) if version == 1 else (16, True, True)):
            raise SystemExit("Unexpected tracked identity result")


def report(owner, revision, before):
    from eiel_composition.science_run_report import build_science_report_v1

    def write(path, obj):
        data = json.dumps(obj).encode()
        path.write_bytes(data)
        return {"path": str(path), "file_sha256": sha256(data).hexdigest()}

    run, plan = owner / "runtime", owner / "plan"
    run.mkdir()
    plan.mkdir()
    refs = {k: write(plan / k, {}) for k in ("base_campaign_plan", "science_context")}
    write(plan / "science_request_plan_receipt.json", {"resolved_inputs": refs})
    rows = {"world_results": [{"value": 17}], "series": list(range(65)),
            "strategy_attribution_result": {"world_results": [{"value": 23}],
                                            "classification_counts": {"A": 1}}}
    result = {"runtime_root": str(run), "materialization_root": str(plan),
              "status": "COMPLETED", "ok": True,
              "lifecycle_closeout": {"inventory_complete": True, "terminal_status": "completed"},
              "aggregate": {"result": write(run / "aggregate.json", rows)}}
    md = build_science_report_v1(owner=owner, request={}, result=result, source={"commit": revision})
    saved = json.loads(md.split("## Results\n", 1)[1].split("```json\n", 1)[1].split("```", 1)[0])
    nested = saved["strategy_attribution_result"]
    print("DEF-006 Markdown builder: top-level rows, nested rows, 65 values retained =",
          saved.get("world_results") == rows["world_results"],
          nested.get("world_results") == rows["strategy_attribution_result"]["world_results"],
          saved.get("series") == rows["series"])
    old = {"strategy_attribution_result": {"classification_counts": {"A": 1}},
           "series": {"row_count": 65, "detail": "raw rows deliberately not retained"}}
    if saved != (old if before else rows):
        raise SystemExit("Unexpected report contents")


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--revision", choices=REVISIONS, required=True)
    args = cli.parse_args()
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
        cli.error("Use python3 -IBS for isolated imports")
    revision, digest = REVISIONS[args.revision]
    before = args.revision == "before"
    with tempfile.TemporaryDirectory() as tmp:
        owner = Path(tmp).resolve()
        sources(args.root, owner / "src", revision, digest)
        print(revision)
        mutation(before)
        traits(before)
        report(owner, revision, before)


if __name__ == "__main__":
    main()
