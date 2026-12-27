"""Exploratory screen. Uses only the four earlier development origins."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import compare
else:
    import compare

WIDTHS = (8, 6, 4, 12, 16, 24, 2, 3, 1)
RISKS = (384, 320, 288)
MODES = {0: "intact", 3: "cut", 5: "repeat", 1: "blind"}
KEYS = [(i, w) for w in WIDTHS for i in range(4)]
HEADER = ["i", "seed", "host", "width", "center", "stage"] + compare.BASE + compare.PRELIM
STAGES = compare.TRAIN + [
    f"{risk}_{minimum}_{mode}{ext}" for risk in RISKS for minimum in (31,60)
    for mode in MODES for ext in ("_start", "")
]


def validate(task, rows):
    i, w = task
    if len(rows) != len(STAGES):
        raise ValueError("incomplete case")
    for row, name in zip(rows, STAGES):
        key = (i, *compare.seeds(i, True), w, 32, name)
        if len(row) != len(HEADER) or row[:6] != list(map(str, key)):
            raise ValueError("wrong identity or order")
        arm = MODES[int(name.split("_")[2])] if "_" in name else None
        limit = 2400 if name in compare.TRAIN else 1800 if name.endswith("_start") else 5400
        compare.totals(dict(zip(HEADER[6:], map(int, row[6:]))), limit,
                       arm if arm in ("intact", "cut") else None, False)
    return rows


def one(exe, task):
    i, w = task
    cmd = [exe, str(i), str(w), "32", *map(str, RISKS)]
    return validate(task, list(csv.reader(subprocess.check_output(cmd, text=True).splitlines())))


def report(path):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("wrong header")
        rows = list(reader)
    m = len(STAGES)
    if len(rows) != m * len(KEYS):
        raise ValueError("incomplete panel")
    for j, k in enumerate(KEYS):
        validate(k, rows[j*m:(j+1)*m])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["width", "risk", "minimum", "arm", "survivors", "breeders", "previous", "joint"])
    for j, name in enumerate(STAGES):
        if name in compare.TRAIN or name.endswith("_start"):
            continue
        risk, minimum, mode = map(int, name.split("_"))
        for w in WIDTHS:
            batch = [dict(zip(HEADER[6:], map(int, x[6:]))) for x in rows[j::m] if int(x[3]) == w]
            def rate(a,b):
                return sum((x[a]-x[b])/max(1,x["paired"]) for x in batch)/4
            probe = [rate("up","down"), rate("opposed","reverse")] if mode in (0,3) else ["",""]
            writer.writerow([w,risk,minimum,MODES[mode],sum(x["alive"]>0 for x in batch),
                             sum(x["breeders"] for x in batch)/4,*probe])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    if not args.score_only:
        compare.produce(args.output, args.jobs, HEADER, "screen.cpp", KEYS, one)
    report(args.output)
