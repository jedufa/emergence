"""Audit the fixed comparison CSVs without importing the simulator or scorer."""
import argparse
import csv
from math import floor, isclose
from pathlib import Path

import numpy as np

STEPS = {"warm": 3600, "first": 6000, "add": 9000, "rise": 12000, "hard": 14400}
ARMS = {
    "transport": ("flux", "on"),
    "both_hold": ("flux", "on", "noise_a", "noise_b", "cut", "a1", "a3", "b0", "b2",
                  "on_noise_a", "on_noise_b"),
}
LABELS = ("survival_frozen", "survival_ongoing", "information_frozen", "timing_frozen",
          "feedback_frozen", "information_ongoing")
COUNTS = ("alive births breeders decisions good bad earned lost mutations gg gb bg bb ggg "
          "ggb gbg gbb total_waste local empty elapsed minimum").split()


def expected_keys():
    for path, arms in ARMS.items():
        for stage in STEPS:
            yield path, stage
        for arm in arms:
            yield path, arm + "_start"
            yield path, arm


def checkpoint(r, previous, end, mutable, full):
    # All intervals start either at founding or at the last live checkpoint.
    before, last, waste = (previous[k] for k in ("alive", "elapsed", "total_waste"))
    active = r["elapsed"] - last
    n, b, d = r["alive"], r["births"], r["decisions"]
    minimum = r["minimum"]
    if (min(r.values()) < 0 or n > 512 or n > before+b or minimum > min(n, before)
            or (n > 0) != (minimum > 0) or not last <= r["elapsed"] <= end
            or (n and r["elapsed"] != end) or bool(before) != bool(active)
            or not active*max(1, minimum) <= d <= active*512
            or r["breeders"] > b or 2*b > d or r["mutations"] > 2*36*b
            or (not mutable and r["mutations"])):
        raise ValueError("population, time or inheritance")
    cells = ("gg", "gb", "bg", "bb")
    good, bad = r["good"], r["bad"]
    if (d != sum(r[c] for c in cells) or any(r["g"+c] > r[c] for c in cells)
            or good+bad > sum(r["g"+c] for c in cells)
            or (full and (good > r["ggg"] or bad > sum(r["g"+c] for c in cells[1:])))
            or not good <= r["earned"] <= 7*good or not bad <= r["lost"] <= 7*bad):
        raise ValueError("decisions or signed intake")
    # Gross harvest includes spoiled uptake. Conservative transport leaves
    # native decay as the only sink, bounded by 1,024 removals per active tick.
    removal = waste + d + r["earned"] + r["lost"] - r["total_waste"]
    if (not 0 <= removal <= 1024*active or r["total_waste"] > 4095*1024
            or r["local"] > min(r["total_waste"], 4095*n) or r["empty"] > n):
        raise ValueError("site or waste budget")


def check_origin(records):
    if set(records) != set(expected_keys()):
        raise ValueError("missing or unexpected path or stage")
    founder = dict(alive=256, elapsed=0, total_waste=0)
    for path, arms in ARMS.items():
        previous = founder
        for stage, end in STEPS.items():
            current = records[path, stage]
            checkpoint(current, previous, end, True, stage == "hard")
            previous = current
        for arm in arms:
            previous = founder
            for suffix, end in (("_start", 1800), ("", 7200)):
                current = records[path, arm+suffix]
                checkpoint(current, previous, end, arm.startswith("on"), True)
                previous = current
                if (not records[path, "hard"]["alive"] and not arm.startswith("on")
                        and current != records[path, "flux"+suffix]):
                    raise ValueError("frozen blank control diverged")
    if all(not records[path, "hard"]["alive"] for path in ARMS):
        for arm in ("flux_start", "flux", "on_start", "on"):
            if records["transport", arm] != records["both_hold", arm]:
                raise ValueError("matched blank recipients diverged")


def read(path):
    with path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["seed", "host", "a", "b", "path", "stage", *COUNTS]:
            raise ValueError("bad header")
        cases = []
        for i in range(96):
            identity = (1010000033 + 2161*i, 1020000019 + 2179*i,
                        (1,-1,1,-1)[i%4], (1,1,-1,-1)[i%4])
            records = {}
            for key in expected_keys():
                r = next(reader, None)
                if (not r or None in r or (r["path"], r["stage"]) != key
                        or tuple(int(r[k]) for k in ("seed", "host", "a", "b")) != identity):
                    raise ValueError(f"origin {i} missing, extra or reordered record")
                records[key] = {k: int(r[k]) for k in COUNTS}
            check_origin(records)
            cases.append(records)
        if next(reader, None) is not None:
            raise ValueError("extra cases")
    return cases


def differences(records):
    def advantage(arm):
        return (int(records["both_hold", arm]["alive"] > 0)
                - int(records["transport", arm]["alive"] > 0))

    def gap(arm, *controls):
        return min(records["both_hold", arm]["breeders"] - records["both_hold", c]["breeders"]
                   for c in controls)

    return (advantage("flux"), advantage("on"), gap("flux", "noise_a", "noise_b"),
            gap("flux", "a1", "a3", "b0", "b2"), gap("flux", "cut"),
            gap("on", "on_noise_a", "on_noise_b"))


def percentile(sorted_sample, p):
    offset = (len(sorted_sample)-1)*p
    i = floor(offset)
    return sorted_sample[i] + (offset-i)*(sorted_sample[i+1]-sorted_sample[i])


def recompute(cases):
    diff = np.array([differences(records) for records in cases], dtype=np.int64)
    n = len(cases)
    indices = np.random.default_rng(1010321).integers(n, size=(20000, n))
    weights = np.array([np.bincount(sample, minlength=n) for sample in indices])
    draws = np.sort((weights @ diff)/n, axis=0)
    for name, x, sample in zip(LABELS, diff.T, draws.T):
        lo, hi, lower, upper = [percentile(sample, p) for p in (0.025, 0.975, 1/240, 239/240)]
        yield dict(name=name, n=n, mean=sum(x)/n, lower95=lo, upper95=hi, lower_family=lower,
                   upper_family=upper, wins=int(sum(x > 0)), ties=int(sum(x == 0)),
                   losses=int(sum(x < 0)), positive=int(lower > 0))


def verify(cases, effects):
    with effects.open() as f:
        reported = list(csv.DictReader(f))
    if len(reported) != len(LABELS):
        raise ValueError("effect count")
    for computed, row in zip(recompute(cases), reported):
        if computed.keys() != row.keys() or computed["name"] != row["name"]:
            raise ValueError("effect identity")
        for key in computed.keys() - {"name"}:
            if not isclose(computed[key], float(row[key]), abs_tol=1e-10, rel_tol=1e-12):
                raise ValueError(f"{row['name']} {key} mismatch")


def summary(cases):
    for path, stage in expected_keys():
        rows = [r[path, stage] for r in cases]
        yield dict(path=path, stage=stage, survivors=sum(r["alive"] > 0 for r in rows),
                   breeding_survivors=sum(r["alive"] > 0 and r["breeders"] > 0 for r in rows),
                   breeders=sum(r["breeders"] for r in rows), births=sum(r["births"] for r in rows),
                   alive=sum(r["alive"] for r in rows), decisions=sum(r["decisions"] for r in rows),
                   elapsed=sum(r["elapsed"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("effects", type=Path)
    p.add_argument("summary", type=Path)
    args = p.parse_args()
    cases = read(args.cases)
    verify(cases, args.effects)
    stats = list(summary(cases))
    with args.summary.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(stats)
    print(f"Verified {len(cases)*len(stats)} checkpoints and {len(LABELS)} paired effects.")
