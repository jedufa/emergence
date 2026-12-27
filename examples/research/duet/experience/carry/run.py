"""Reproduce the two-way cost transfer from founding to 115,200 ticks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.upkeep import analyze as a

ARMS = ("free", "pool128", "own128")


def schedule(arm):
    return [(phase,i) for phase,stop in
            (("source",24), ("short",4), ("switch",4 if arm=="own128" else 16),
             ("hard",16 if arm=="own128" else 4)) for i in range(1,stop+1)]


def validate(key, rows):
    seed,arm = key
    return a.validate(seed,arm,rows,spec=schedule(arm),
                      switch="pool128" if arm=="own128" else "own128")


def cases():
    return [(k,arm) for k in a.KEYS for arm in ARMS]


def run(path, jobs):
    start = time.monotonic()
    keys = cases()
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/"world"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                        "-O3", HERE/"world.cpp", "-o", exe], check=True)

        def episode(key):
            seed, name = key
            result = subprocess.check_output([exe], text=True, input=f"{seed} {name}\n")
            rows = list(csv.reader(result.splitlines()))
            validate(key,rows)
            return rows

        with path.open("x", newline="") as out, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(a.HEADER)
            for i, rows in enumerate(pool.map(episode,keys),1):
                writer.writerows(rows)
                out.flush()
                if not i%3:
                    print(f"{i}/{len(keys)} in {time.monotonic()-start:.1f}s", flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=range(1,17))
    args = cli.parse_args()
    run(args.output,args.jobs)
