"""Post hoc follow-up. Compare longer tests only after matching all frozen endpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile

import numpy as np
if __package__:
    from . import plan, replicate
else:
    import plan, replicate

HORIZONS = (900, 1800, 3600, 7200)
SIMPLE = (0, 1, 4, 13)
HEADER = ("after", *plan.HEADER)


def replay(root, jobs):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "extend"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                        Path(__file__).with_name("continue.cpp"), "-o", exe], check=True)

        def one(i):
            inputs = "".join(",".join(map(str, c)) + "\n" for c in replicate.cases(i))
            return subprocess.check_output([exe], input=inputs, text=True)

        with ThreadPoolExecutor(jobs) as pool:
            result = "".join(pool.map(one, range(replicate.N)))
        with (root / "extended.csv").open("x") as f:
            f.write(",".join(HEADER) + "\n" + result)


def load(root):
    cases = [c for i in range(replicate.N) for c in replicate.cases(i)]
    with (root / "replication.csv").open() as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != plan.HEADER:
            raise ValueError("unexpected replication schema")
        original = list(reader)
    plan.validate(cases, original)
    with (root / "extended.csv").open() as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != HEADER:
            raise ValueError("unexpected follow-up schema")
        rows = list(reader)
    if len(rows) != len(cases) * len(HORIZONS):
        raise ValueError("wrong number of observations")
    for j, after in enumerate(HORIZONS):
        current = rows[j::len(HORIZONS)]
        if any(int(r[0]) != after for r in current):
            raise ValueError("unexpected horizon order")
        observed = [r[1:] for r in current]
        if j == 0 and observed != original:
            raise ValueError("replication endpoint mismatch")
        if any((r[:9], r[-3:-1], r[23]) != (o[:9], o[-3:-1], o[23])
               or int(r[10]) - int(r[12]) != int(o[10]) - int(o[12])
               or (o[9] == "0" and r[9] != "0") for r, o in zip(observed, original)):
            raise ValueError("history changed")
        # Update the elapsed length for the row bounds only.
        elapsed = str(2700 + after)
        plan.validate([(*c[:6], int(elapsed)) for c in cases],
                      [[*r[:6], elapsed, *r[7:]] for r in observed])
        yield after, np.array([list(map(int, r[:-3])) for r in observed]).reshape(
            replicate.N, len(replicate.ARMS), -1)


def score(root):
    print("after,outcome,control,intact_mean,control_mean,delta,lower95,upper95,wins,ties,losses")
    ids = np.random.default_rng(99819).integers(0, replicate.N, (20000, replicate.N))
    for after, panel in load(root):
        by_arm = dict(zip(replicate.ARMS, panel.transpose(1, 0, 2)))
        train = np.array([by_arm[a][:, 10] - by_arm[a][:, 12] for a in SIMPLE])
        chosen = train.argmax(axis=0)
        for metric in ("alive", "test_breeders", "breeders"):
            values = {a: r[:, plan.HEADER.index(metric)] for a, r in by_arm.items()}
            if metric == "alive":
                values = {a: (x > 0).astype(int) for a, x in values.items()}
            simple = np.array([values[a] for a in SIMPLE])
            values["best_after"] = simple.max(axis=0)
            values["most_train_births"] = simple[chosen, np.arange(replicate.N)]
            for a, x in values.items():
                if a == 8:
                    continue
                d = values[8] - x
                bounds = np.quantile(d[ids].mean(axis=1), [.025, .975])
                print(after, metric, a, values[8].mean(), x.mean(), d.mean(),
                      *bounds, sum(d > 0), sum(d == 0), sum(d < 0), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        replay(args.root, args.jobs)
    score(args.root)
