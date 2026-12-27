"""Run the frozen recipient panel from delay/confirm.py and delay/wiring.py outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from .. import confirm, wiring
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import confirm
    import wiring


COUNTERS = confirm.HEADER[11:]
HEADER = "seed host draw mapping arm stop food waste empty".split() + COUNTERS
STOPS = (0, 200, 600, 1200, 1800)


def cells(i):
    _, host, _ = confirm.seeds(i)
    a, b = 810000011 + i * 2017, 815000013 + i * 2039
    return [(host, host, "replay"), (a, a, "ordinary"), (a, b, "ordinary"),
            (b, a, "ordinary"), (b, b, "ordinary"), (a, a, "fourth"), (a, a, "frozen")]


def census(path, data):
    """Preserve wiring.cpp's living-slot order for counter-based draws."""
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != wiring.HEADER:
            raise ValueError("unexpected wiring header")
        genomes = []
        for i in range(confirm.N):
            seed, _, mapping = confirm.seeds(i)
            for tick, stage in [(3600, "train"), (5400, "intact")]:
                expected = data["selected", stage]
                n = expected["alive"][i]
                rows = np.array([list(map(int, next(reader))) for _ in range(n)],
                                dtype=int).reshape(n, len(wiring.HEADER))
                if (np.any(rows[:, :2] != [seed, tick]) or len(set(rows[:, 2])) != len(rows)
                        or np.any(rows[:, 2] <= 0) or np.any(abs(rows[:, 3]) > 1)
                        or np.any(abs(rows[:, 4:]) > 3)
                        or np.sum(rows[:, 3] == mapping) != expected["pos"][i]
                        or np.sum(rows[:, 3] == -mapping) != expected["neg"][i]):
                    raise ValueError(f"mismatched donor census for origin {i}, tick {tick}")
                if stage == "intact":
                    genomes.append(rows[:, 3:])
        if next(reader, None) is not None:
            raise ValueError("extra donor rows")
    return genomes


def validate(i, groups, rows, data):
    seed, _, mapping = confirm.seeds(i)
    if len(rows) != len(groups) * len(STOPS):
        raise ValueError("wrong number of observations")
    for j, (host, draw, arm) in enumerate(groups):
        block = rows[j * len(STOPS):(j + 1) * len(STOPS)]
        previous = None
        for stop, row in zip(STOPS, block):
            if (len(row) != len(HEADER) or row[:6] != list(map(str, (seed, host, draw, mapping, arm, stop)))
                    or not all(v.isascii() and v.isdigit() for v in row[6:])):
                raise ValueError(f"invalid recipient identity or counters for origin {i}")
            r = dict(zip(HEADER[6:], map(int, row[6:])))
            if (r["alive"] > 512 or r["empty"] > r["alive"] or r["mutations"]
                    or r["pos"] + r["neg"] > r["alive"]
                    or r["breeders"] > r["births"] or 2 * r["births"] > r["decisions"]
                    or r["good"] + r["bad"] > r["decisions"] or r["decisions"] > stop * 512
                    or not r["good"] <= r["earned"] <= 7 * r["good"]
                    or not r["bad"] <= r["lost"] <= 7 * r["bad"]
                    or (not r["alive"] and (r["food"] or r["waste"]))
                    or (stop == 0 and (r["alive"] != 256 or r["decisions"]))):
                raise ValueError(f"invalid recipient counts for origin {i}")
            if previous is not None and (any(r[k] < previous[k] for k in COUNTERS[1:-2])
                                         or (not previous["alive"] and r != previous)):
                raise ValueError(f"invalid cumulative trajectory for origin {i}")
            previous = r
            if arm == "replay" and stop in (0, 1800):
                src = data["selected", "late" if stop else "late_start"]
                if any(r[k] != src[k][i] for k in COUNTERS):
                    raise ValueError(f"original recipient replay failed for origin {i}")
    return rows


def run(panel, wiring_csv, output, jobs):
    data = confirm.load(panel)
    genomes = census(wiring_csv, data)
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "recipient"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                        Path(__file__).with_name("recipient.cpp"), "-o", exe], check=True)

        def one(i):
            seed, _, mapping = confirm.seeds(i)
            source = f"{seed} {mapping} {len(genomes[i])}\n" + "".join(
                " ".join(map(str, row)) + "\n" for row in genomes[i])
            result = []
            for groups in (cells(i)[:1], cells(i)[1:]):
                lines = "".join(f"{h} {d} {arm}\n" for h, d, arm in groups)
                out = subprocess.check_output([exe], input=source + lines, text=True)
                result.extend(validate(i, groups, list(csv.reader(out.splitlines())), data))
            return result

        partial = output / "recipients.part"
        with partial.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for i, rows in enumerate(pool.map(one, range(confirm.N)), 1):
                writer.writerows(rows)
                f.flush()
                if i == 1 or i % 8 == 0:
                    print(f"{i}/{confirm.N} complete", flush=True)
        partial.rename(output / "recipients.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("wiring_csv", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2, choices=[1, 2])
    args = p.parse_args()
    run(args.panel, args.wiring_csv, args.output, args.jobs)
