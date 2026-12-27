"""Replay selected-arm populations and export all living circuit genomes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import confirm
else:
    import confirm

GENES = ["in0", "in1", "r00", "r01", "r10", "r11"] + [
    f"{action}{i}" for action in ("rest", "north", "east", "south", "west", "gather", "attack")
    for i in range(2)]
HEADER = ["seed", "tick", "uid", "exact"] + [f"{c}_{name}" for c in "ab" for name in GENES]


def run(root, output, jobs):
    data = confirm.load(root)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "wiring"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                        Path(__file__).with_name("wiring.cpp"), "-o", exe], check=True)

        def one(i):
            seed, _, mapping = confirm.seeds(i)
            out = subprocess.check_output([exe], input=f"{seed} {mapping}\n", text=True)
            rows = iter(csv.reader(out.splitlines()))
            result = []
            for t, arm in [(3600, "train"), (5400, "intact")]:
                observed = list(map(int, next(rows)))
                expected = [data["selected", arm][k][i] for k in confirm.HEADER[11:]]
                if observed != [seed, t, 0, *expected]:
                    raise ValueError(f"unmatched population for {seed} at {t}")
                seen = set()
                for _ in range(expected[0]):
                    r = list(map(int, next(rows)))
                    if (len(r) != len(HEADER) or r[:2] != [seed, t] or r[2] <= 0 or r[2] in seen
                            or abs(r[3]) > 1 or any(abs(x) > 3 for x in r[4:])):
                        raise ValueError("invalid agent record")
                    seen.add(r[2])
                    result.append(r)
            if next(rows, None) is not None:
                raise ValueError("trailing data")
            return result

        with output.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for rows in pool.map(one, range(confirm.N)):
                writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel_dir", type=Path)
    p.add_argument("new_csv", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    run(args.panel_dir, args.new_csv, args.jobs)
