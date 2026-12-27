"""Prospective paired CPU test of acquired two-tick control and transfer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
if __package__:
    from .paired import summarize
else:
    from paired import summarize

N = 128
HEADER = ("seed host mapping source arm lag1 lag2 lag3 cut1 cut2 cut3 "
          "alive births breeders decisions good bad earned lost mutations pos neg").split()
COMMON = "train start host host_clean intact".split()
EXTRA = ("cut unrelated inverted withdraw mutating steady host_cut host_unrelated host_one "
         "host_three host_blank clean_cut clean_one clean_three late_start late late_cut "
         "late_one late_three late_unrelated late_clean frozen frozen_cut ongoing_start ongoing").split()
SOURCES = ("selected", "baseline", "noise", "benign", "no_feedback", "immediate")
ORDER = [(src, arm) for src in SOURCES for arm in COMMON + (
    EXTRA if src == "selected" else ["full_signal", "late_start", "late"] if src in ("noise", "benign") else []
)]
DEN = 256 * 4 * 7


def seeds(i):
    return 450000011 + i * 2027, 470000017 + i * 2081, 1 if i % 2 == 0 else -1


def validate(i, rows):
    if len(rows) != len(ORDER):
        raise ValueError("incomplete origin")
    for row, key in zip(rows, ORDER):
        if (len(row) != len(HEADER) or tuple(row[3:5]) != key
                or tuple(map(int, row[:3])) != seeds(i)):
            raise ValueError("wrong identity, order or schema")
        r = dict(zip(HEADER[5:], map(int, row[5:])))
        if (any(abs(r[k]) > DEN for k in HEADER[5:11]) or r["cut2"] or r["cut3"]
                or min(r[k] for k in HEADER[11:]) < 0
                or r["pos"] + r["neg"] > r["alive"] or r["alive"] > 512
                or r["breeders"] > r["births"] or 2 * r["births"] > r["decisions"]
                or r["good"] + r["bad"] > r["decisions"]
                or not r["good"] <= r["earned"] <= 7 * r["good"]
                or not r["bad"] <= r["lost"] <= 7 * r["bad"]):
            raise ValueError(f"invalid counters in {key}")
        if key[1].endswith("start") and (r["alive"] != 256 or r["decisions"]):
            raise ValueError("incorrect transplant population")
        if key[1] not in ("train", "steady", "mutating") and r["mutations"]:
            raise ValueError("unexpected new circuit mutation")
    return rows


def run(root, jobs):
    root.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "transfer"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                        Path(__file__).with_name("transfer.cpp"), "-o", exe], check=True)

        def one(i):
            data = " ".join(map(str, seeds(i))) + "\n"
            out = subprocess.check_output([exe], input=data, text=True)
            return validate(i, list(csv.reader(out.splitlines())))

        with (root / "panel.csv").open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for rows in pool.map(one, range(N)):
                writer.writerows(rows)
                f.flush()


def load(root):
    with (root / "panel.csv").open() as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("unexpected header")
        rows = list(reader)
    if len(rows) != N * len(ORDER):
        raise ValueError("unexpected number of rows")
    for i in range(N):
        validate(i, rows[i * len(ORDER):(i + 1) * len(ORDER)])
    return {key: {k: np.array([int(r[j]) for r in rows[i::len(ORDER)]])
                  for j, k in enumerate(HEADER) if j not in (3, 4)}
            for i, key in enumerate(ORDER)}


def effects(data):
    def x(arm, metric="breeders", source="selected"):
        return data[source, arm][metric]

    def alive(source):
        return (x("intact", "alive", source) > 0).astype(int)

    return {
        "survival_cleanup": alive("selected") - alive("baseline"),
        "recurrent_use": x("intact") - x("cut"),
        "signal_use": x("intact") - x("unrelated"),
        "early_action_selection": (x("start", "lag2") - x("start", "lag2", "noise")) / DEN,
        "late_action_specificity": (x("late_start", "lag2") -
                                    np.maximum(abs(x("late_start", "lag1")),
                                               abs(x("late_start", "lag3")))) / DEN,
        "transfer_feedback": x("late") - x("late_cut"),
        "transfer_timing": x("late") - np.maximum(x("late_one"), x("late_three")),
        "transfer_progress": x("late") - x("host"),
        "transfer_no_mutations": x("frozen") - x("frozen_cut"),
    }


def score(root):
    records = summarize(effects(load(root)), seed=99831, draws=20000)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if not args.score_only:
        run(args.root, args.jobs)
    score(args.root)
