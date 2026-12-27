"""Replay the exploratory CPU pilot on dedicated development origins."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile

import plan

HERE = Path(__file__).resolve().parent
GAPS = (400, 850, 1400)


def cases(i):
    # Reuse an origin across access schedules. Count it once in paired inference.
    return [(150000007 + 1009 * i, arm, 2, gap, 0, 1500, 3600)
            for gap in GAPS for arm in range(plan.BUNDLE)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "reference"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", "-DWEEK_CPU_MAIN",
                        HERE / "reference.cpp", "-o", exe], check=True)

        def one(i):
            path = args.output / f"origin-{i:03d}.csv"
            inputs = cases(i)
            data = "".join(",".join(map(str, c)) + "\n" for c in inputs)
            out = subprocess.check_output([exe], input=data, text=True)
            rows = list(csv.reader(out.splitlines()))
            plan.validate(inputs, rows)
            # Demand the same initial world, and identical training before transfer.
            if len({r[-3] for r in rows}) != 1:
                raise ValueError("unmatched initial world")
            for arm in range(plan.BUNDLE):
                if rows[arm][-2] != rows[32+arm][-2]:
                    raise ValueError("mismatch before changing access")
            with path.open("x") as f:
                f.write(out)
            return out

        with ThreadPoolExecutor(args.jobs) as pool:
            result = "".join(pool.map(one, range(64)))
        with (args.output / "pilot.csv").open("x") as f:
            f.write(",".join(plan.HEADER) + "\n" + result)


if __name__ == "__main__":
    main()
