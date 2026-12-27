"""Reproduce the exploratory CPU screens, separate from the prospective test.

Run all screens with 'python3 screens.py OUTPUT', or select e.g.
'python3 screens.py OUTPUT --only w4 w6 --jobs 2'. Each CSV includes kind
and threshold even where the original experiment kept them fixed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import subprocess
import tempfile


NATIVE, SUPPLIED, EVOLVE, CUT, SCRAMBLE = 0, 1, 2, 5, 6
INPUT = "seed kind threshold lag gain rate risk ticks test arm".split()
COUNTERS = "alive births bred decisions good bad earned lost mutations pos neg".split()
HEADER = INPUT + ["mode"] + ["t_" + k for k in COUNTERS] + COUNTERS


@dataclass(frozen=True)
class Screen:
    seed: int
    origins: int
    ticks: int
    test: int
    risks: tuple
    gains: tuple
    rates: tuple
    kinds: tuple = (0,)
    thresholds: tuple = (32,)
    width: int = 2


# Risk codes 1100–1105 and 1200–1204 select the four- and six-stage
# schedules in screen.cpp. Width comparisons reuse the same origins.
SCREENS = {
    "first": Screen(413000009, 6, 2000, 1000, (128, 256, 384, 512), (96, 128, 64), (16, 48)),
    "second": Screen(414000009, 5, 2400, 900, (256, 448, 640), (32, 64, 96), (16, 48),
                     thresholds=(40, 48, 56)),
    "third": Screen(415000009, 6, 2800, 1100, (0, 48, 96, 144), (32, 64, 96), (12, 32, 64)),
    "ramp": Screen(416000009, 10, 3600, 1100, tuple(range(1100, 1106)), (64, 96, 128), (32, 64)),
    "ramp2": Screen(417000009, 12, 6000, 1200, tuple(range(1200, 1205)), (80, 112), (16, 32)),
    "diverse": Screen(418000009, 14, 3600, 1200, (1102, 1100), (96,), (12, 32),
                      kinds=(0, 1, 2, 3, 4, 5)),
    "w4": Screen(419000009, 12, 3600, 1200, (1102,), (64, 96, 128), (8, 16, 24), width=4),
    "w6": Screen(419000009, 12, 3600, 1200, (1102,), (64, 96, 128), (4, 8, 12), width=6),
    "rare": Screen(420000009, 12, 3600, 1200, (1102, 1100, 1101, 96, 144), (64, 96), (16, 32),
                   kinds=(10,)),
    "burst": Screen(421000009, 16, 3600, 1100, (1102,), (96, 128), (16, 40),
                    kinds=(0, 30, 50, 80, 120)),
    "layer": Screen(422000009, 12, 3600, 1100, (1102, 1100, 1101), (96, 128), (8, 16, 32, 64),
                    kinds=(200,)),
    "decay": Screen(424000009, 10, 3600, 1100, (1102, 1101, 256), (96,), (16, 32),
                    kinds=(0, 1000, 2000, 4000, 8000)),
    "ecology": Screen(425000009, 10, 3600, 1100, (128, 256, 384, 512, 640, 1024), (96,),
                      (8, 16, 32), kinds=(1000,)),
}


def treatments(name):
    """Yield gain, mutation rate, risk and arm in original input order."""
    s = SCREENS[name]
    if name == "first":
        # Only this screen varies risk fastest and runs supplied controls first.
        for gain, risk in product(s.gains, s.risks):
            yield gain, 0, risk, SUPPLIED
        for gain, rate, risk in product(s.gains, s.rates, s.risks):
            yield gain, rate, risk, EVOLVE
        for risk in s.risks:
            yield 96, 0, risk, NATIVE
        return
    for risk in s.risks:
        for gain, rate in product(s.gains, s.rates):
            yield gain, rate, risk, EVOLVE
        if name in ("second", "third"):
            yield 96, 0, risk, NATIVE
        if name == "second":
            yield 96, 0, risk, SUPPLIED


def cases(name):
    s = SCREENS[name]
    for i, kind, threshold in product(range(s.origins), s.kinds, s.thresholds):
        for gain, rate, risk, arm in treatments(name):
            yield s.seed + 1009 * i, kind, threshold, 2, gain, rate, risk, s.ticks, s.test, arm


def modes(case):
    return (EVOLVE, CUT, SCRAMBLE) if case[-1] == EVOLVE else (case[-1],)


def replay(exe, case):
    data = " ".join(map(str, case)) + "\n"
    output = subprocess.check_output([exe], input=data, text=True)
    rows = [tuple(map(int, row)) for row in csv.reader(output.splitlines())]
    if (len(rows) != len(modes(case)) or any(
            len(row) != len(HEADER) or row[:11] != case + (mode,) or min(row[11:]) < 0
            for row, mode in zip(rows, modes(case)))):
        raise ValueError(f"invalid screen output for {case}")
    return rows


def run(root, names, jobs):
    root.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(jobs) as pool:
        for name in names:
            width = SCREENS[name].width
            exe = Path(tmp) / f"screen-{width}"
            if not exe.exists():
                subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                                f"-DSTREAM_WIDTH={width}", Path(__file__).with_name("screen.cpp"),
                                "-o", exe], check=True)
            print(f"Running {name}", flush=True)
            path = root / f"{name}.csv"
            partial = path.with_suffix(".part")
            with partial.open("x", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(HEADER)
                # Independent processes, ordered output even for early extinctions.
                for rows in pool.map(lambda case: replay(exe, case), cases(name)):
                    writer.writerows(rows)
            partial.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="new directory for the output CSV files")
    parser.add_argument("--only", nargs="+", choices=SCREENS, help="default is all screens")
    parser.add_argument("--jobs", type=int, default=4, help="number of concurrent screen processes")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run(args.root, dict.fromkeys(args.only or SCREENS), args.jobs)
