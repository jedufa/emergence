"""Verify every initial row against the frozen replication before scoring UIDs."""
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

NAMES = "seed uid solver food reads erased_reads lifetime erased_lifetime births erased_births".split()


def run(root, jobs):
    with (root / "replication.csv").open() as f:
        reader = csv.reader(f)
        if tuple(next(reader)) != plan.HEADER:
            raise ValueError("unexpected replication schema")
        data = list(reader)
    plan.validate([c for i in range(replicate.N) for c in replicate.cases(i)], data)
    expected = {r[0]: (r[8], r[-2]) for r in data if r[1] == "8"}
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "focal"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                        Path(__file__).with_name("focal.cpp"), "-o", exe], check=True)

        def one(i):
            lines = subprocess.check_output([exe, str(i)], text=True).splitlines()
            seed, marker, count, fork = lines[0].split(",")
            if (seed != str(replicate.cases(i)[0][0]) or marker != "0"
                    or expected[seed] != (count, fork) or int(count) != len(lines) - 1):
                raise ValueError(f"unmatched transfer for {seed}")
            rows = list(csv.reader(lines[1:]))
            if (len({r[1] for r in rows}) != int(count) or
                    any(r[0] != seed or int(r[1]) <= 0 or len(r) != len(NAMES) for r in rows)):
                raise ValueError("bad UID records")
            return rows

        with ThreadPoolExecutor(jobs) as pool:
            groups = list(pool.map(one, range(replicate.N)))
    with (root / "focal.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(NAMES)
        writer.writerows(r for group in groups for r in group)
    print("subset,worlds_with_agents,agents,mean_per_start,lower95,upper95,more,tied,fewer")
    for name, mask in (("all", lambda r: True), ("solver", lambda r: r[2] == "1"),
                       ("both", lambda r: r[2] == r[3] == "1"),
                       ("other", lambda r: r[2] == "0")):
        values = [[int(r[8]) - int(r[9]) for r in g if mask(r)] for g in groups]
        individuals = np.array([x for g in values for x in g])
        means = np.array([np.mean(g) if g else 0 for g in values])
        samples = np.random.default_rng(99818).choice(means, (20000, len(groups))).mean(axis=1)
        print(name, sum(bool(g) for g in values), len(individuals), means.mean(),
              *np.quantile(samples, [.025, .975]), sum(individuals > 0),
              sum(individuals == 0), sum(individuals < 0), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.root, args.jobs)
