"""Development screen for two simultaneous sources of spoilage."""
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess
import argparse

FIELDS = ("seed units a b lag gain mu design clearance stage alive births breeders decisions "
          "good bad earned lost mutations gg gb bg bb ggg ggb gbg gbb").split()
STAGES = "warm first add rise hard intact noise_a noise_b".split()
FLAGS = ["g++", "-std=c++20", "-O3", "-fno-strict-aliasing"]


def cases(name):
    if name == "initial":
        for i, lag, d, n in product(range(4), [1, 2, 3], [0, 1, 2], [3, 4]):
            yield (820000009+i*2153, n, 1-2*(i%2), 1-2*((i//2)%2), lag, 96, 12, d, 1)
    elif name == "gradual":
        for i, lag, d, n, mu in product(range(4), [1, 2, 3], [4, 5], [2, 3], [8, 16]):
            yield (821000017+i*2153, n, 1-2*(i%2), 1-2*((i//2)%2), lag, 96, mu, d, 1)
    else:
        raise ValueError(name)


def main(root, name, jobs):
    root.mkdir(exist_ok=True, parents=True)
    inputs = list(cases(name))
    def binary(n):
        return root / (name+str(n))
    def compile_one(n):
        subprocess.run(FLAGS+[f"-DDUET_UNITS={n}", Path(__file__).with_name("pilot.cpp"),
                              "-o", binary(n)], check=True)
    def one(case):
        params = " ".join(map(str, (case[0], *case[2:])))
        output = subprocess.check_output([binary(case[1])],input=params+"\n",text=True)
        rows = list(csv.reader(output.splitlines()))
        stages = STAGES if name == "initial" else STAGES[:5]+["circuit"]+STAGES[5:]
        if len(rows) != len(stages):
            raise ValueError("incomplete case")
        for r, stage in zip(rows, stages):
            if len(r) != len(FIELDS) or r[:10] != list(map(str, (*case, stage))):
                raise ValueError("wrong treatment")
        return rows
    with ThreadPoolExecutor(jobs) as pool, (root/(name+".csv")).open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        list(pool.map(compile_one, sorted({x[1] for x in inputs})))
        for rows in pool.map(one, inputs):
            writer.writerows(rows)
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    main(args.root, args.name, args.jobs)
