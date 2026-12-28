"""Census of matched single physical edits and receptor encodings."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile

from . import oracle
from ..reversal import census
from ..reversal.census import BUILDS, FAMILIES, check, digest, emit, p, save

HERE = Path(__file__).resolve().parent
METRICS = ("hidden", "scores", "switch", "joint", "screen")


def flags(v):
    return dict(hidden=v[12] > 0, scores=v[13] > 0, switch=v[14] > 0, joint=v[15]+v[16] > 0,
                screen=bool(v[17]))


def individual(row, records, checks):
    seed = row["seed"]
    if not records:
        status = "ineligible" if row["sample_active"] else "lost"
        return dict(seed=seed, status=status)
    original, edits = records[0], records[1:]
    result = dict(seed=seed, status="tested", uid=int(row["capture"]["agent"]),
                  audit_checks=checks, attempts=len(edits),
                  changed=sum(e["changed"] for e in edits),
                  expressed=sum(e["expressed"] for e in edits),
                  records_sha256=digest(emit(records)), arms={})
    for code in oracle.CODES:
        current = original["arms"][code]
        baseline = flags(current)
        responses = [e["arms"][code] for e in edits]
        events = [flags(v) for v in responses]
        counts = {k: sum(event[k] for event in events) for k in METRICS}
        first = {}
        for k in ("switch", "joint", "screen"):
            if not baseline[k] and counts[k]:
                index = next(j for j, event in enumerate(events) if event[k])
                first[k] = dict(edit=edits[index]["proposal"], outcome=responses[index])
        result["arms"][code] = dict(intact=current, counts=counts, first=first,
                                      joint_pairs=sum(v[15]+v[16] for v in responses))
    return result


def summarize(individuals):
    tested = [r for r in individuals if r["status"] == "tested"]
    result = dict(assigned=len(individuals), tested=len(tested), empty=sum(not r["attempts"] for r in tested),
                  lost=sum(r["status"] == "lost" for r in individuals),
                  ineligible=sum(r["status"] == "ineligible" for r in individuals),
                  arms={}, interaction={})
    for field in ("attempts", "changed", "expressed", "audit_checks"):
        result[field] = sum(r[field] for r in tested)
    changes = {}
    for code in oracle.CODES:
        stats, changes[code] = {}, {}
        data = [r["arms"][code] for r in tested]
        for k in METRICS:
            intact = [int(flags(a["intact"])[k]) for a in data]
            weights = [Fraction(a["counts"][k], r["attempts"]) if r["attempts"] else Fraction(b)
                       for a, r, b in zip(data, tested, intact, strict=True)]
            change = sum(weights, Fraction()) - sum(intact)
            changes[code][k] = change
            stats[k] = dict(intact=sum(intact), gaining=sum(not b and w > 0 for b, w in zip(intact, weights)),
                            losing=sum(b and w < 1 for b, w in zip(intact, weights)),
                            proposals=sum(a["counts"][k] for a in data),
                            mean_after=float(sum(weights) / len(tested)) if tested else None,
                            tested_delta=float(change / len(tested)) if tested else None,
                            yield_delta=float(change / len(individuals)))
        stats["joint_pairs"] = dict(intact=sum(sum(a["intact"][15:17]) for a in data),
                                    proposals=sum(a["joint_pairs"] for a in data))
        result["arms"][code] = stats
    for k in METRICS:
        diff = changes["both"][k] - changes["raw"][k]
        result["interaction"][k] = dict(tested=float(diff / len(tested)) if tested else None,
                                        yield_per_assignment=float(diff / len(individuals)))
    return result


def run(folder, raw=None):
    folder.mkdir(exist_ok=True, parents=True)
    data = census.HERE / "data"
    design = census.assignments()
    groups = {family: census.read(data, family, design) for family in FAMILIES}
    messages = {f: b"".join(oracle.requests(row, f) for row in rows if row["capture"])
                for f, rows in groups.items()}
    recorded, stamps = {}, {}
    for mode in BUILDS:
        with tempfile.TemporaryDirectory() as work:
            source = HERE / "neighbor.cpp"
            exe = p.stress.driver.old.opening.build(Path(work), mode, source, customize=p.stress.customize)
            stamps[mode] = census.stamp(exe, mode, source, ("../access/PLAN.md", "../access/run.py",
                                                           "../access/oracle.py", "native.py", "census.py",
                                                           "protocol.py", "../persistence.py"))
            for family, message in messages.items():
                output = subprocess.check_output([exe], input=message)
                check(recorded.setdefault(family, output) == output, "alternate build disagreement")
                print(mode, family, output.count(b"\n"), digest(output), flush=True)
    result = dict(version=1, scope="cold controller copies under fixed scores, no live fitness or births",
                  families={})
    for family, rows in groups.items():
        raw_bytes = recorded[family]
        survey = oracle.verify_rows(rows, iter(raw_bytes.splitlines()), family)
        individuals = [individual(row, records, checks) for row, records, checks in survey]
        check([r["seed"] for r in individuals] == design[family], "lost origin")
        payload = b"".join(map(emit, individuals))
        report = summarize(individuals)
        report.update(input_sha256=digest(messages[family]), native_sha256=digest(raw_bytes),
                      census_sha256=digest((data / (family + ".jsonl")).read_bytes()),
                      details_sha256=digest(payload))
        result["families"][family] = report
        save(folder / (family + ".jsonl"), payload)
        if raw:
            raw.mkdir(exist_ok=True, parents=True)
            save(raw / (family + ".in"), messages[family])
            save(raw / (family + ".out"), raw_bytes)
    for mode, value in stamps.items():
        save(folder / (mode + ".sources"), value)
    save(folder / "summary.json", (json.dumps(result, sort_keys=True, indent=2) + "\n").encode())
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", type=Path, help="write new or require byte-identical receipts in this folder")
    cli.add_argument("--raw", type=Path, help="optional outside-checkout inputs and per-proposal traces")
    args = cli.parse_args()
    if args.record:
        run(args.record, args.raw)
    else:
        with tempfile.TemporaryDirectory() as work:
            run(Path(work), args.raw)
            for path in Path(work).iterdir():
                check(path.read_bytes() == (HERE / "data" / path.name).read_bytes(), "receipt drift " + path.name)
