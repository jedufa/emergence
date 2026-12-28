"""Rebuild all detached decisions, verify both native routes and freeze receipts."""

import argparse
import json
from pathlib import Path
import tempfile

from . import census, controls, native, protocol
from .census import BRANCHES, BUILDS, FAMILIES, check, digest, emit, save


def classify(plan, row, trace):
    cap = row["capture"]
    result = dict(seed=plan.seed, uid=None, screen=False, census_sha256=digest(emit(row)))
    if not cap:
        result["status"] = "ineligible" if row["sample_active"] else "lost"
        return result, b"", b""

    result.update(status="tested", uid=int(cap["agent"]), age=int(cap["age"]),
                  site=int(cap["site"]), slot=int(cap["slot"]), width=int(cap["width"]),
                  schedule=vars(plan), eligible=row["eligible"])
    assessment, message, truth = native.assess(plan, cap)
    result.update(assessment)
    shortcuts = controls.shortcuts(plan)
    result["rivals"] = {name: score["post"] for name, score in shortcuts.items()}
    result["margins"] = protocol.margins(result["branches"], list(shortcuts.values()))
    if trace is not None:
        trace.mkdir(exist_ok=True, parents=True)
        save(trace / f"{plan.seed}.inputs", message)
        save(trace / f"{plan.seed}.trace", truth)
    return result, message, truth


def report(rows, tests):
    sample = [r for r in tests if r["status"] == "tested"]
    n = len(sample)
    flagged = sum(r["screen"] for r in sample)
    gaps = [g for r in sample for g in r["probes"]]
    result = dict(assigned=len(rows), tested=n, lost=sum(t["status"] == "lost" for t in tests),
                  ineligible=sum(t["status"] == "ineligible" for t in tests),
                  failed=0, flags=flagged, assigned_interval95=controls.wilson(flagged, len(rows)),
                  tested_interval95=controls.wilson(flagged, n),
                  pass_with_margins=sum(t["screen"] and t["margins"]["passes"] for t in sample),
                  ticks=sum(r["ticks"] for r in rows), decisions=sum(r["decisions"] for r in rows),
                  updates=sum(r["updates"] for r in sample), nonempty=sum(r["width"] > 0 for r in sample),
                  variable_choices=sum(len(set(r["branches"]["informative"]["actions"])) > 1 for r in sample),
                  bounds={}, branches={}, gaps=dict(pairs=len(gaps) * 4))
    for k in ("both", "variable", "gap_both", "gap_variable", "driven", "persistent"):
        result["bounds"][k] = sum(bool(t["bounds"][k]) for t in sample)
    for k in ("hidden", "scores", "switches", "both_correct"):
        result["gaps"][k] = dict(pairs=sum(g[k] for g in gaps),
                                  individuals=sum(any(g[k] for g in t["probes"]) for t in sample))
    for branch in BRANCHES:
        items = [r["branches"][branch] for r in sample]
        profile = dict(choices=64 * n, hits=sum(b["hits"] for b in items),
                       misses=sum(b["misses"] for b in items), net=sum(b["net"] for b in items),
                       changes_from_informative=sum(b["actions"] != t["branches"]["informative"]["actions"]
                                                    for b, t in zip(items, sample, strict=True)),
                       action_counts=[sum(b["actions"].count(str(i)) for b in items) for i in range(7)])
        for k in ("post", "first", "last"):
            profile[k] = [sum(b[k][j] for b in items) for j in range(2)]
        profile["never_six_of_eight"] = [sum(b["latency"][j] is None for b in items) for j in range(2)]
        result["branches"][branch] = profile
    return result


def generate(folder, out, trace=None):
    out.mkdir(exist_ok=True, parents=True)
    groups = census.assignments()
    messages, truth = bytearray(), bytearray()
    summary = dict(version=1, families={}, builds=list(BUILDS),
                   scope="detached, fixed base scores, discovery only, no live resource changes")
    evidence = {}
    for family in FAMILIES:
        raw = (folder / (family + ".jsonl")).read_bytes()
        for mode in BUILDS:
            expected = f"{digest(raw)}  {family}.jsonl\n".encode()
            check((folder / f"{mode}-{family}.sha256").read_bytes() == expected, "missing build agreement")
        rows = census.read(folder, family, groups)
        assessed = []
        for row in rows:
            plan = protocol.schedule(row["seed"], family)
            result, payload, expected = classify(plan, row, trace)
            assessed.append(result)
            messages.extend(payload)
            truth.extend(expected)
        evidence[family] = b"".join(map(emit, assessed))
        family_report = report(rows, assessed)
        family_report.update(census_sha256=digest(raw), assay_sha256=digest(evidence[family]))
        summary["families"][family] = family_report
    native.verify(messages, truth, out)
    summary.update(inputs_sha256=digest(messages), oracle_sha256=digest(truth))
    for family, payload in evidence.items():
        save(out / (family + "-assay.jsonl"), payload)
    save(out / "summary.json", (json.dumps(summary, sort_keys=True, indent=2) + "\n").encode())
    return summary


def verify(folder):
    with tempfile.TemporaryDirectory() as tmp:
        report = generate(folder, Path(tmp))
        for path in Path(tmp).iterdir():
            check((folder / path.name).read_bytes() == path.read_bytes(), "changed evidence " + path.name)
        return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--record", action="store_true", help="write or require identical records")
    cli.add_argument("--trace", type=Path, help="optional external trace directory for --record")
    args = cli.parse_args()
    check(args.record or args.trace is None, "trace requires --record")
    result = generate(args.folder, args.folder, args.trace) if args.record else verify(args.folder)
    for name, family in result["families"].items():
        print(name, {k: v for k, v in family.items() if k != "branches"})
