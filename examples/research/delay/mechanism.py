"""Exploratory waste and recurrent-link controls. One independent origin per row group."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile

N = 48
HEADER = ("seed mapping blind cleanup arm alive births breeders decisions good bad "
          "earned lost mutations pos neg").split()


def cases(i):
    seed = 490000009 + 2089 * i
    mapping = 1 if i % 2 == 0 else -1
    return [(seed, mapping, blind, cleanup, arm)
            for blind in (0, 1) for cleanup in (0, 1)
            for arm in (["train", "usual", "extra"] +
                        (["no_cross", "no_self", "ongoing"] if cleanup and not blind else []))]


def run(path, jobs):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "mechanism"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                        Path(__file__).with_name("mechanism.cpp"), "-o", exe], check=True)

        def one(i):
            ids = cases(i)
            data = " ".join(map(str, ids[0][:2])) + "\n"
            out = subprocess.check_output([exe], input=data, text=True)
            rows = list(csv.reader(out.splitlines()))
            if len(rows) != len(ids):
                raise ValueError("incomplete origin")
            for r, expected in zip(rows, ids):
                if len(r) != len(HEADER) or r[:5] != list(map(str, expected)):
                    raise ValueError("identity mismatch")
                if not 0 <= int(r[7]) <= int(r[6]) or not 0 <= int(r[5]) <= 512:
                    raise ValueError("invalid counts")
            return rows

        with path.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for rows in pool.map(one, range(N)):
                writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.jobs)
