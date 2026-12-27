"""Replay 18 historical S2400 cases with the new CPU reference and verify both frames.

The archived tables were produced by the independent serial experiments.
All starts, including early extinctions, remain in the comparison. This
regression suite was selected after observing outcomes and is not new evidence
of treatment effects. It does not execute CUDA or launch the campaign.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
# Freeze the independent oracle, including the particular shards below.
ARCHIVE = {
    "duplication/data/panel.csv": "45e8f5b065f69028147a85ca6766134dbc2149cd3abe2e2d87ca8bb8231101be",
    "duplication/withdrawal/rows.csv": "b0065a2cec8a68e4887298da1078e94e4175b12b44e98a25726bb84b7f6dd717",
    "duplication/withdrawal/follow.csv": "a7fc79b77c1fbb8f60fac5ef89562795c6553426e7002085e458605dd28f2d18",
    "origin_link/no_new/data/states.csv": "de4b10eb5944838cfd1031cc04287bdd971220ae8265598bd4f6f3642a8fc158",
    "origin_link/no_new/data/entered_04.csv": "e787a88e1ea080331170bbb8d2f1192d50fe5e487216c4170bb9a5db55bc35a0",
    "linkage/data/states_01.csv": "1c80e93b61b3d5e1b2974382194e9eb7769bc2282584bb34e43f39915200de79",
    "linkage/data/windows_02.csv": "77ba73a4c02d072393e202e8ceafa4497fcf191b69154b378e0d45b7fc89aaf2",
}
INPUT = "seed mode law intervention field prefix ticks".split()
COLUMNS = INPUT + (
    "dev_ticks dev_decisions dev_births dev_paid growths deletions point_changes "
    "up_attempts down_attempts eligible populated placed inherited lost entry_active "
    "width deep carriers marks removed active live_ticks decisions births paid altered "
    "joint packet_eligible switched changed loci copies mosaics native_mutations "
    "entry_hash final_hash"
).split()
DEVELOP = "ticks decisions births paid".split()
CHALLENGE = "ticks decisions births paid altered".split()


def read(name):
    raw = (ROOT / name).read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE[name]:
        raise ValueError(f"archive digest mismatch for {name}")
    return list(csv.DictReader(raw.decode("ascii").splitlines()))


def select(table, **keys):
    return [r for r in table if all(r[k] == str(v) for k, v in keys.items())]


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def duplication():
    panel = read("duplication/data/panel.csv")
    rows = read("duplication/withdrawal/rows.csv")
    follow = read("duplication/withdrawal/follow.csv")
    seed = 3957669562
    # All withdrawals, older reading substitution, blank and randomized
    # controls, a surviving randomized arm, a new food field, no survivors.
    cases = [(seed, 1, intervention, seed) for intervention in range(5)]
    cases += [(seed, mode, 0, seed) for mode in (0, 2)]
    cases += [(3953802300, 2, i, 3953802300) for i in (0, 1, 4)]
    cases += [(seed, 1, i, 4019913137) for i in (2, 3)]
    cases += [(3950000034, 0, 0, 3950000034)]
    for origin, mode, action, field in cases:
        row, = select(panel, seed=origin, mode=mode)
        expected = {"dev_" + k: int(row[k]) for k in DEVELOP}
        for k in "growths eligible populated placed inherited lost width deep carriers marks".split():
            expected[k] = int(row[k])
        expected.update(entry_active=int(row["active"]), entry_sha256=row["entry_sha256"])
        if action in (2, 3):
            if field == origin:
                # The earlier observer numbers units from zero.
                end, = select(rows, seed=origin, mode=mode, unit=2, operation=action-2)
            else:
                end, = select(follow, seed=origin, mode=mode, field=field, arm=action+1)
            expected["removed"] = int(end["entries"])
        else:
            arm = {0: "normal", 1: "remove", 4: "third"}[action] + "_"
            end = {k[len(arm):]: v for k, v in row.items() if k.startswith(arm)}
            expected["removed"] = expected["marks"] if action == 1 else 0
        expected.update(active=int(end["active"]), end_sha256=end["sha256"])
        for k in CHALLENGE:
            expected["live_ticks" if k == "ticks" else k] = int(end[k])
        yield (origin, mode, 0, action, field, 57600, 14400), expected


def linkage():
    # An unmarked origin for which whole and row passage have different
    # outcomes. Original packet experiments restored the source directly.
    # Here every case must also regenerate that source from the founder key.
    seed = 3863005896
    state, = select(read("origin_link/no_new/data/states.csv"), seed=seed, phase="source")
    dev = select(read("origin_link/no_new/data/entered_04.csv"), seed=seed, phase="source")
    if [int(r["part"]) for r in dev] != list(range(1, 25)):
        raise ValueError("incomplete source history")
    source = {"dev_" + k: total(dev, k) for k in DEVELOP}
    source.update(growths=total(dev, "additions"), entry_active=int(state["living"]),
                  entry_sha256=state["sha256"], width=int(dev[-1]["power"]),
                  deep=int(dev[-1]["deep"]), carriers=0, marks=0, removed=0,
                  populated=0, placed=0, inherited=0, lost=0)
    for k in "deletions point_changes up_attempts down_attempts native_mutations".split():
        source[k] = total(dev, k)
    states = read("linkage/data/states_01.csv")
    windows = read("linkage/data/windows_02.csv")
    for law, arm in enumerate(("whole", "rare", "rows", "block", "silent")):
        end, = select(states, seed=seed, field=seed, arm=arm)
        parts = select(windows, seed=seed, field=seed, arm=arm)
        if not parts or [int(r["part"]) for r in parts] != list(range(1, len(parts)+1)):
            raise ValueError("incomplete linkage history")
        expected = dict(source, active=int(parts[-1]["active"]), end_sha256=end["sha256"],
                        end_native_sha256=end["native_sha256"], packet_eligible=total(parts, "eligible"))
        for k in CHALLENGE + "joint switched changed loci copies mosaics".split():
            expected["live_ticks" if k == "ticks" else k] = total(parts, k)
        yield (seed, 0, law, 0, seed, 57600, 14400), expected


def check(exe, item):
    case, expected = item
    expected = dict(expected, **dict(zip(INPUT, case)))
    data = (" ".join(map(str, case)) + "\n").encode("ascii")
    result = {"case": case, "passed": False}
    try:
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "frame"
            p = subprocess.run([exe, "--archive", path], input=data, capture_output=True, timeout=600)
            if p.returncode:
                result.update(exit_code=p.returncode, stderr_sha256=sha256(p.stderr).hexdigest())
                return result
            lines = p.stdout.splitlines()
            fields = lines[0].split(b" ") if len(lines) == 1 else []
            if len(fields) != len(COLUMNS) or any(not v.isdigit() or len(v) > 20 for v in fields):
                result.update(error="invalid numeric output", stdout_sha256=sha256(p.stdout).hexdigest())
                return result
            observed = dict(zip(COLUMNS, map(int, fields)))
            # The fast in-process hashes cover different bytes. Compare
            # independent SHA-256 digests of the original boundary format.
            for suffix in ("entry", "end"):
                raw = path.with_suffix("." + suffix).read_bytes()
                observed[suffix + "_sha256"] = sha256(raw).hexdigest()
                if suffix == "end":
                    observed["end_native_sha256"] = sha256(raw[:265472]).hexdigest()
            diff = {k: {"expected": v, "actual": observed[k]}
                    for k, v in expected.items() if observed[k] != v}
            result.update(passed=not diff, differences=diff, checks=len(expected),
                          entry_sha256=observed["entry_sha256"], end_sha256=observed["end_sha256"],
                          active=observed["active"], row=lines[0].decode("ascii"),
                          row_sha256=sha256(lines[0]).hexdigest())
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["error"] = type(exc).__name__
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exe", type=Path, required=True, help="CPU reference with --archive support")
    cli.add_argument("--out", type=Path, required=True, help="new JSON evidence file")
    workers = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    cli.add_argument("--jobs", type=int, default=workers or 1)
    args = cli.parse_args()
    if args.jobs < 1 or args.out.exists():
        cli.error("use positive --jobs and an unused --out path")
    exe = args.exe.resolve(strict=True)
    digest = sha256(exe.read_bytes()).hexdigest()
    cases = [*duplication(), *linkage()]
    with ThreadPoolExecutor(min(args.jobs, len(cases))) as pool:
        results = list(pool.map(lambda item: check(exe, item), cases))
    count = sum(r["passed"] for r in results)
    summary = dict(archive_sha256=ARCHIVE, executable_sha256=digest, input_columns=INPUT,
                   harness_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   total=len(results), passed=count, results=results)
    with args.out.open("x", encoding="ascii") as dst:
        json.dump(summary, dst, indent=2, sort_keys=True)
        dst.write("\n")
    print(f"{count}/{len(results)} CPU archive comparisons passed")
    return int(count != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
