"""One process per uninterrupted history. Observations never change its state."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.growth.pilot import OUTPUT

HEADER = ("seed route period part start eligible older newer both " + OUTPUT).split()
GARDEN = "seed label policy active cases pp pn np nn".split()
KEYS = [(3850000031 + 11717*i, route) for i in range(24) for route in ("121", "212")]


def build(tmp):
    exe = Path(tmp)/"world"
    subprocess.run(["g++", "-std=c++20", "-O3", "-DDUET_UNITS=2", "-fno-strict-aliasing",
                    HERE/"run.cpp", "-o", exe], check=True)
    return exe


def one(exe, key):
    r = subprocess.run([exe], input="%s %s\n" % key, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-400:])
    for data, n, header in ((r.stdout, 72, HEADER), (r.stderr, 6, GARDEN)):
        rows = data.splitlines()
        if len(rows) != n or any(len(row.split(",")) != len(header) for row in rows):
            raise ValueError("damaged output")
    return r.stdout, r.stderr


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--one", choices=range(len(KEYS)), type=int)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    keys = KEYS if args.one is None else [KEYS[args.one]]
    t = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool, \
            (args.out/"panel.csv").open("x") as f, (args.out/"garden.csv").open("x") as g:
        exe = build(tmp)
        print(",".join(HEADER), file=f)
        print(",".join(GARDEN), file=g)
        for i, (live, fixed) in enumerate(pool.map(lambda k: one(exe,k), keys), 1):
            print(live, file=f, flush=True, end="")
            print(fixed, file=g, flush=True, end="")
            print(f"{i}/{len(keys)} in {time.monotonic()-t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
