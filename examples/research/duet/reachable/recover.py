"""Replay only the shared stages, curve 3 and intact transfer of establish.csv."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from .. import establish, bridge
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import establish
    import bridge

HERE = Path(__file__).resolve().parent
STAGES = bridge.layout(()) + [(3, name) for name in ("extra", "rise", "hard", "intact")]


def expected(panel):
    establish.load(panel)  # Original schema and complete-order checks.
    with panel.open() as f:
        rows = [r for r in list(csv.reader(f))[1:] if (int(r[4]), r[5]) in STAGES]
    return [rows[i:i+len(STAGES)] for i in range(0, len(rows), len(STAGES))]


def replay(panel, output, jobs):
    blocks = expected(panel)
    output.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "recover"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", "-DDUET_UNITS=4",
                        HERE / "recover.cpp", "-o", exe], check=True)

        def one(i):
            data = output / f"{i:03d}.csv"
            out = subprocess.check_output([exe, data], input=f"{i}\n", text=True)
            observed = list(csv.reader(out.splitlines()))
            if observed != blocks[i]:
                raise ValueError(f"mismatch at origin {i}")
            return observed

        with (output / "replay.csv").open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(bridge.HEADER)
            for i, rows in enumerate(pool.map(one, range(establish.N)), 1):
                writer.writerows(rows)
                f.flush()
                print(i, "of", establish.N, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    replay(args.panel, args.output, args.jobs)
