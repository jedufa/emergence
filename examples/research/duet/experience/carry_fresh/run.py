"""Reproduce the fresh cost panel from founding to 115,200 ticks."""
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

SEEDS = [3880000037 + 10889*i for i in range(64)]
ARMS = ("pool128", "own128")
SPEC = [(p,i) for p,n in (("source",24),("short",4),("third",4),("hard",16)) for i in range(1,n+1)]


def validate(key, rows):
    data = a.validate(*key,rows,spec=SPEC)
    a.require(all(not v["empty_payers"] for (p,i),v in data.items() if p!="source"),
              "challenge payment not personal")
    return data


def cases():
    return [(k,arm) for k in SEEDS for arm in ARMS]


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
                if not i%4:
                    print(f"{i}/{len(keys)} in {time.monotonic()-start:.1f}s", flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=range(1,17))
    args = cli.parse_args()
    run(args.output,args.jobs)
