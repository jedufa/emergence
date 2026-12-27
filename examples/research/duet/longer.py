"""Explore adding a forecast three ticks in the past."""
import argparse
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import csv
if __package__:
    from .pilot import FLAGS, FIELDS
else:
    from pilot import FLAGS, FIELDS

HEADER = "seed units a b mu design gain".split()+FIELDS[9:]
STAGES = "warm first add middle rise hard intact noise_a noise_b".split()


def cases():
    for i, d, n, mu in product(range(4), range(4), [3,4], [4,8,16]):
        yield (824000017+i*2153, n, 1-2*(i%2), 1-2*((i//2)%2), mu, d, 96)


def run(root, jobs):
    def binary(n):
        return root / ("longer"+str(n))
    def compile_one(n):
        subprocess.run(FLAGS+[f"-DDUET_UNITS={n}", Path(__file__).with_name("longer.cpp"),
                              "-o", binary(n)], check=True)
    def one(case):
        params = " ".join(map(str, (case[0], *case[2:])))
        output = subprocess.check_output([binary(case[1])],input=params+"\n",text=True)
        rows = list(csv.reader(output.splitlines()))
        if len(rows) != len(STAGES):
            raise ValueError("incomplete case")
        for r, stage in zip(rows, STAGES):
            if len(r) != len(HEADER) or r[:8] != list(map(str, (*case, stage))):
                raise ValueError("wrong treatment")
        return rows
    root.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(jobs) as pool, (root/"longer.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        list(pool.map(compile_one, [3,4]))
        for rows in pool.map(one, cases()):
            writer.writerows(rows)
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    run(args.root, args.jobs)
