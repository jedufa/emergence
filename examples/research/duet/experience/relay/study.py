"""Paired relay follow-up. Run all 48 original origins once."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.seven import study as seven

KEYS = [(seed, 12) for seed in seven.KEYS]


def run(path, jobs, keys=KEYS):
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as stream:
        exe = Path(work)/"world"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"world.cpp", "-o", exe], check=True)

        def one(key):
            text = subprocess.check_output([exe], input=f"{key[0]} 12 0\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            seven.validate(key, rows)
            return rows

        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(seven.HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for i, rows in enumerate(pool.map(one, keys), 1):
                writer.writerows(rows)
                stream.flush()
                print(f"{i}/{len(keys)} validated in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=4, choices=range(1, 5))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not args.check:
        run(args.output, args.jobs)
    print(len(dict(seven.decode(args.output, KEYS))), "verified pairs of origin and cap")
