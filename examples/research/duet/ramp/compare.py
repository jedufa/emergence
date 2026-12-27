"""Prospective paired comparison of joint plateaus against the recovery schedule."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from .. import recovery
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import recovery

N = 96
HEADER = recovery.HEADER + ["elapsed", "minimum"]
SHIFTS = ["a1", "a3", "b0", "b2"]
CONTROLS = ["noise_a", "noise_b", "cut", *SHIFTS, "on_noise_a", "on_noise_b"]


def seeds(i):
    return 1010000033 + 2161*i, 1020000019 + 2179*i, 1-2*(i % 2), 1-2*((i//2) % 2)


def layout():
    for path in ("transport", "both_hold"):
        for stage, end in zip(recovery.TRAIN, (3600, 6000, 9000, 12000, 14400)):
            yield path, stage, end
        for arm in ["flux", "on"] + (CONTROLS if path == "both_hold" else []):
            yield path, arm+"_start", 1800
            yield path, arm, 7200


ORDER = list(layout())


def validate(key, rows):
    if len(rows) != len(ORDER):
        raise ValueError("incomplete case")
    for row, (path, stage, end) in zip(rows, ORDER):
        if len(row) != len(HEADER) or row[:6] != list(map(str, (*key, path, stage))):
            raise ValueError("unexpected identity")
        x = dict(zip(HEADER[6:], map(int, row[6:])))
        if stage == "warm" or stage.endswith("_start"):
            tick, alive = 0, 256
        elapsed = x["elapsed"] - tick
        if (min(x.values()) < 0 or x["alive"] > 512 or x["breeders"] > x["births"]
                or x["empty"] > x["alive"] or x["local"] > x["total_waste"]
                or x["total_waste"] > 1024*4095 or x["minimum"] > min(alive, x["alive"])
                or x["elapsed"] > end or (x["alive"] and x["elapsed"] != end)
                or (not alive and (elapsed or x["alive"]))
                or not elapsed <= x["decisions"] <= 512*elapsed):
            raise ValueError("invalid demographic or ecological totals")
        if stage not in recovery.TRAIN and not stage.startswith("on") and x["mutations"]:
            raise ValueError("recipient mutation")
        cells = ["gg", "gb", "bg", "bb"]
        if (x["decisions"] != sum(x[k] for k in cells) or any(x["g"+k] > x[k] for k in cells)
                or x["good"] + x["bad"] > sum(x["g"+k] for k in cells)
                or 2*x["births"] > x["decisions"] or not x["good"] <= x["earned"] <= 7*x["good"]
                or not x["bad"] <= x["lost"] <= 7*x["bad"]):
            raise ValueError("invalid decision totals")
        tick, alive = x["elapsed"], x["alive"]
    return rows


def run(output, jobs, keys):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"compare"
        subprocess.run(recovery.panel.FLAGS + [Path(__file__).with_suffix(".cpp"), "-o", exe],
                       check=True)

        def one(key):
            data = " ".join(map(str, key)) + "\n"
            raw = subprocess.check_output([exe], input=data, text=True)
            return validate(key, list(csv.reader(raw.splitlines())))

        with ThreadPoolExecutor(jobs) as pool, output.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one, keys):
                writer.writerows(batch)
                f.flush()


def load(path):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("unexpected header")
        rows = list(reader)
    m = len(ORDER)
    if len(rows) != m*N:
        raise ValueError("incomplete panel")
    for i in range(N):
        validate(seeds(i), rows[i*m:(i+1)*m])
    return {(p, s): {k: np.array([int(r[h]) for r in rows[i::m]])
                     for h, k in enumerate(HEADER) if k not in ("path", "stage")}
            for i, (p, s, _) in enumerate(ORDER)}


def effects(data):
    def survival(arm, path="both_hold"):
        return (data[path, arm]["alive"] > 0).astype(int)

    def gain(arm, controls):
        def late(name):
            return data["both_hold", name]["breeders"]
        return late(arm) - np.maximum.reduce([late(c) for c in controls])

    return dict(
        survival_frozen=survival("flux") - survival("flux", "transport"),
        survival_ongoing=survival("on") - survival("on", "transport"),
        information_frozen=gain("flux", ["noise_a", "noise_b"]),
        timing_frozen=gain("flux", SHIFTS),
        feedback_frozen=gain("flux", ["cut"]),
        information_ongoing=gain("on", ["on_noise_a", "on_noise_b"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    if not args.score_only:
        run(args.output, args.jobs, [seeds(i) for i in range(N)])
    stats = recovery.panel.summarize(effects(load(args.output)), seed=1010321, draws=20000)
    w = csv.DictWriter(sys.stdout, list(stats[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(stats)
