"""Independent test of the cumulative crossover, fixed before running these origins."""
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

N = 192
ARMS = (0, 1, 2, 4, 8, 9, 10, 11, 13)
SIMPLE = (0, 1, 4, 13)
HORIZONS = (900, 1800, 3600)
HEADER = ("after", *plan.HEADER)
TESTS = ("early_simple_minus_intact", "late_intact_minus_simple",
         "late_intact_minus_erased", "late_intact_minus_inverted",
         "late_intact_minus_unrelated")


def cases(i):
    return [(320000011 + i * 2017, a, 2, 1400, 0, 1500, 3600) for a in ARMS]


def run(root, jobs):
    root.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "confirm"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                        "-DW32_CONFIRM_CROSSOVER", Path(__file__).with_name("continue.cpp"),
                        "-o", exe], check=True)

        def one(i):
            data = "".join(",".join(map(str, c)) + "\n" for c in cases(i))
            return subprocess.check_output([exe], input=data, text=True)

        with ThreadPoolExecutor(jobs) as pool:
            result = "".join(pool.map(one, range(N)))
        with (root / "crossover.csv").open("x") as f:
            f.write(",".join(HEADER) + "\n" + result)


def panels(root):
    inputs = [c for i in range(N) for c in cases(i)]
    with (root / "crossover.csv").open() as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != HEADER:
            raise ValueError("unexpected schema")
        rows = list(reader)
    if len(rows) != len(inputs) * len(HORIZONS):
        raise ValueError("incomplete panel")
    previous = None
    for j, after in enumerate(HORIZONS):
        window = rows[j::len(HORIZONS)]
        if any(int(r[0]) != after or int(r[7]) != 3600 for r in window):
            raise ValueError("schedule mismatch")
        observed = [r[1:] for r in window]
        elapsed = 2700 + after
        plan.validate([(*c[:6], elapsed) for c in inputs],
                      [[*r[:6], str(elapsed), *r[7:]] for r in observed])
        if previous is not None:
            for a, b in zip(previous, observed):
                if (a[:9] != b[:9] or a[-3:-1] != b[-3:-1] or a[23] != b[23]
                        or int(a[10]) - int(a[12]) != int(b[10]) - int(b[12])
                        or (a[9] == "0" and b[9] != "0")
                        or any(int(a[k]) > int(b[k]) for k in (10, 11, 12, 13))):
                    raise ValueError("changing history or lost counts")
        previous = observed
        yield {arm: np.array([list(map(int, r[:-3])) for r in observed[i::len(ARMS)]])
               for i, arm in enumerate(ARMS)}


def effects(early, late):
    full = plan.HEADER.index("breeders")
    test = plan.HEADER.index("test_breeders")

    def excess(panel):
        best = np.maximum.reduce([panel[a][:, full] for a in SIMPLE])
        return panel[8][:, full] - best

    return np.column_stack([-excess(early), excess(late),
                            *(late[8][:, test] - late[a][:, test] for a in (9, 10, 11))])


def score(root):
    early, _, late = panels(root)
    d = effects(early, late)
    samples = np.random.default_rng(99820).integers(0, N, (20000, N))
    print("endpoint,mean,lower99,upper99,wins,ties,losses,positive")
    for j, name in enumerate(TESTS):
        x = d[:, j]
        lo, hi = np.quantile(x[samples].mean(axis=1), [.005, .995])
        print(name, x.mean(), lo, hi, sum(x > 0), sum(x == 0), sum(x < 0), int(lo > 0), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        run(args.root, args.jobs)
    score(args.root)
