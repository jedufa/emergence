"""Prospective follow-up to the W32 access pilot. CPU only, NumPy for intervals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile

import numpy as np
if __package__:
    from . import plan
else:
    import plan


ARMS = (0, 1, 2, 4, 8, 9, 10, 11, 12, 13)
N = 96
ENDPOINTS = ("erase", "invert", "replace_input", "best_simple", "solver_gain")


def cases(i):
    return [(210000011 + i * 1223, a, 2, 1400, 0, 1500, 3600) for a in ARMS]


def run(root, jobs):
    root.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "reference"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", "-DWEEK_CPU_MAIN",
                        Path(__file__).with_name("reference.cpp"), "-o", exe], check=True)

        def one(i):
            data = "".join(",".join(map(str, c)) + "\n" for c in cases(i))
            out = subprocess.check_output([exe], input=data, text=True)
            plan.validate(cases(i), list(csv.reader(out.splitlines())))
            return out

        with ThreadPoolExecutor(jobs) as pool:
            result = "".join(pool.map(one, range(N)))
        (root / "replication.csv").write_text(",".join(plan.HEADER) + "\n" + result)


def endpoints(rows):
    by_arm = {int(r[1]): dict(zip(plan.HEADER[:-3], map(int, r[:-3]))) for r in rows}

    def breeders(i):
        return by_arm[i]["test_breeders"]

    def share(i):
        return by_arm[i]["positive"] / max(1, by_arm[i]["alive"])

    return ([breeders(8) - breeders(i) for i in (9, 10, 11)] +
            [breeders(8) - max(breeders(i) for i in (0, 1, 4, 13)),
             share(8) - share(12)])


def score(root):
    with (root / "replication.csv").open() as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != plan.HEADER:
            raise ValueError("wrong header")
        rows = list(reader)
    plan.validate([c for i in range(N) for c in cases(i)], rows)
    d = np.array([endpoints(rows[j:j + len(ARMS)]) for j in range(0, len(rows), len(ARMS))])
    rng = np.random.default_rng(99817)
    samples = d[rng.integers(0, N, (20000, N))].mean(axis=1)
    bounds = np.quantile(samples, [.005, .025, .975, .995], axis=0)
    print("endpoint,mean,lower99,lower95,upper95,upper99,wins,ties,losses,positive")
    for j, name in enumerate(ENDPOINTS):
        x = d[:, j]
        print(name, x.mean(), *bounds[:, j], sum(x > 0), sum(x == 0), sum(x < 0),
              int(bounds[0, j] > 0), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        run(args.root, args.jobs)
    score(args.root)
