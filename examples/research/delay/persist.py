"""Explore the cost of withdrawing additional cleanup after full exposure."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile
import sys

import numpy as np
if __package__:
    from .paired import summarize
else:
    from paired import summarize

N = 64
SCAN_N = 80
RATES = ("extra", "half", "third", "fourth", "fifth", "ordinary")
HEADER = ("seed mapping arm after alive births breeders decisions good bad "
          "earned lost mutations pos neg").split()
ORDER = [("training", 0), ("challenge", 0)] + [
    (arm, after) for arm in ("extra", "half", "ordinary", "taper", "cut")
    for after in (1800, 3600, 7200)
]


SCAN_ORDER = ORDER[:2] + [(a, t) for a in RATES for t in (1800, 3600, 7200)]


def seeds(i, scan):
    return (530000009 if scan else 510000013) + i * 2027, 1 if i % 2 == 0 else -1


def run(path, jobs, scan=False):
    order = SCAN_ORDER if scan else ORDER
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "persist"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                        *(["-DSTREAM_RECOVERY_SCAN"] if scan else []),
                        Path(__file__).with_name("persist.cpp"), "-o", exe], check=True)

        def one(i):
            seed, mapping = seeds(i, scan)
            out = subprocess.check_output([exe], input=f"{seed} {mapping}\n", text=True)
            rows = list(csv.reader(out.splitlines()))
            if len(rows) != len(order):
                raise ValueError("incomplete origin")
            previous = {}
            for r, (arm, t) in zip(rows, order):
                if len(r) != len(HEADER) or r[:4] != list(map(str, (seed, mapping, arm, t))):
                    raise ValueError("invalid origin or observation time")
                alive, births, breeders = map(int, r[4:7])
                if not 0 <= breeders <= births or not 0 <= alive <= 512:
                    raise ValueError("invalid counts")
                if arm in previous:
                    a, b, c = previous[arm]
                    if (not a and alive) or births < b or breeders < c:
                        raise ValueError("inconsistent observation sequence")
                previous[arm] = alive, births, breeders
            return rows

        with path.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for rows in pool.map(one, range(SCAN_N if scan else N)):
                writer.writerows(rows)


def score_scan(path):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("unexpected recovery schema")
        rows = list(reader)
    order = [(*seeds(i, True), arm, t) for i in range(SCAN_N) for arm, t in SCAN_ORDER]
    if (len(rows) != len(order) or any(row[:4] != list(map(str, key))
                                       for row, key in zip(rows, order))):
        raise ValueError("recovery panel incomplete")
    x = {arm: np.array([(int(r[4]) > 0, int(r[6])) for r in rows
                        if r[2] == arm and r[3] == "7200"]) for arm in RATES}
    d = {arm + "_" + metric: x[arm][:, j] - x["extra"][:, j]
         for arm in RATES[1:] for j, metric in enumerate(["survival", "breeders"])}
    results = summarize(d, seed=99832, draws=20000)
    writer = csv.DictWriter(sys.stdout, list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--scan", action="store_true", help="use the independent six-rate schedule")
    parser.add_argument("--score-only", action="store_true", help="score existing --scan output")
    args = parser.parse_args()
    if args.score_only and not args.scan:
        parser.error("--score-only requires --scan")
    if not args.score_only:
        run(args.output, args.jobs, args.scan)
    if args.scan:
        score_scan(args.output)
