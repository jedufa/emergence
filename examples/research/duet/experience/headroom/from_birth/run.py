"""Regenerate the paid panel. Each job writes one new, independently checkable case."""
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
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.headroom import run as primary

require = primary.require
COST = "assessed exposure billed actual".split()
HEADER = ["lag", *primary.HEADER[:4], *COST, *primary.HEADER[4:]]
SEEDS = [4248000031 + 29179*i for i in range(24)]
ARMS = (*primary.ARMS, "late")
CASES = [(s, a) for s in SEEDS for a in ARMS]


def schedule(arm):
    forks = ["recent", "target", "older"] if arm=="move" else []
    return ([("source", i) for i in range(1, 25)] +
            [(phase, i) for phase in forks + ["hard"] for i in range(1, 5)])


def build(tmp, alternative=False):
    exe = tmp/"world"
    flags = ["-O2", "-ftrivial-auto-var-init=pattern"] if alternative else ["-O3"]
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                    *flags, HERE/"world.cpp", "-o", exe], check=True)
    return exe


def execute(exe, lag, key):
    s, arm = key
    p = subprocess.run([exe], input=f"{s} {arm} {lag}\n", capture_output=True, text=True)
    if p.returncode or p.stderr:
        raise RuntimeError(f"simulation failed for {key}: {p.stderr[-800:]}")
    rows = list(csv.reader(p.stdout.splitlines()))
    require(len(rows)==len(schedule(arm)) and all(len(r)==len(HEADER) for r in rows),
            "truncated case")
    return rows


def panel(out, jobs, lag, cases=CASES, alternative=False):
    start = time.monotonic()
    out.mkdir()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = build(Path(work), alternative)

        def one(case):
            rows = execute(exe, lag, case)
            seed, arm = case
            with (out/f"{seed}_{arm}.csv").open("x", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(HEADER)
                writer.writerows(rows)

        for i, _ in enumerate(pool.map(one, cases), 1):
            print(f"{i}/{len(cases)} in {time.monotonic()-start:.1f}s", flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=range(1,17))
    cli.add_argument("--lag", type=int, default=7, choices=[5,7])
    cli.add_argument("--case", type=int, choices=range(len(CASES)), metavar="INDEX")
    cli.add_argument("--alternative", action="store_true")
    args = cli.parse_args()
    panel(args.out, args.jobs, args.lag, CASES if args.case is None else [CASES[args.case]],
          args.alternative)
