"""Cross prices at the challenge boundary for the 64 preassigned pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[7]))
from examples.research.duet.experience.headroom.from_birth.transfer import panel

SEEDS = panel.ARMS["standard"]
PRICES = panel.DENOMINATOR
CASES = [(seed, price) for seed in SEEDS for price in PRICES]
require = panel.require


def name(seed, price):
    return f"{seed}_{price}.txt"


def compile_driver(work):
    exe = work/"world"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2", "-O3",
                    HERE/"world.cpp", "-o", exe], check=True)
    return exe


def run(exe, raw, case):
    seed, price = case
    p = subprocess.run([exe], input=f"{seed} {PRICES[price]}\n".encode(), capture_output=True)
    if p.returncode or p.stderr:
        raise RuntimeError(f"simulation failed for {case}: {p.stderr[-800:]}")
    require(len(p.stdout.splitlines()) == 57 and p.stdout.endswith(b"\n"), "truncated case")
    with (raw/name(*case)).open("xb") as target:
        target.write(p.stdout)


def simulate(raw, jobs, resume):
    raw.mkdir(exist_ok=resume)
    require({x.name for x in raw.iterdir()} <= {name(*k) for k in CASES}, "unexpected files")
    remaining = [k for k in CASES if not (raw/name(*k)).exists()]
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = compile_driver(Path(work))
        for i, _ in enumerate(pool.map(lambda case: run(exe, raw, case), remaining), 1):
            print(f"{i}/{len(remaining)} in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("--jobs", type=int, default=1, choices=range(1, 17))
    cli.add_argument("--resume", action="store_true", help="skip already written cases from an interrupted run")
    args = cli.parse_args()
    simulate(args.raw, args.jobs, args.resume)
