"""Generate and validate the paired origin panel using at most two CPU workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SEEDS = tuple(800100011 + i * 2017 for i in range(80))
ARMS = "tag minimal cut noise recent first second".split()
DOSES = (1, 2, 32, 256, 512)
TIMES = (128, 512, 1800)
HEADER = ("seed strength decay dose arm tick elapsed alive copies carriers marked_founders "
          "direct births breeders decisions good bad earned lost").split()


def validate(seed, rows):
    expected = [(seed, strength, int(strength == 256), dose, arm, t)
                for strength in (256, 1024) for dose in DOSES for arm in ARMS for t in TIMES]
    if len(rows) != len(expected):
        raise ValueError("incomplete panel")
    tags, neutral, prior = {}, {}, None
    for row, key in zip(rows, expected):
        if len(row) != len(HEADER) or row[:6] != list(map(str, key)):
            raise ValueError("wrong identity or order")
        _, strength, _, dose, arm, tick = key
        v = tuple(map(int, row[6:]))
        (elapsed, alive, copies, carriers, founders, direct, births, breeders,
         decisions, good, bad, earned, lost) = v
        if not (min(v) >= 0 and 0 < elapsed <= tick and (not alive or elapsed == tick)
                and alive <= 512 and founders <= carriers <= alive
                and carriers <= copies <= 2 * carriers and direct <= 2 * births
                and breeders <= births <= decisions // 2 and good + bad <= decisions
                and good <= earned <= 7 * good and bad <= lost <= 7 * bad
                and founders <= (dose + 1) // 2 and (tick < 512 or founders == 0)
                and (dose < 512 or copies == 2 * alive)):
            raise ValueError("invalid counters")
        if tick != TIMES[0] and ((not prior[1] and v != prior) or elapsed < prior[0]
                                 or (tick == 1800 and direct != prior[5])
                                 or any(x < y for x, y in zip(v[5:], prior[5:]))):
            raise ValueError("invalid continuation")
        prior = v
        if arm == "tag":
            tags[strength, dose, tick] = v
            # A different number of inert marks cannot affect the world.
            physical = v[:2] + v[6:]
            if neutral.setdefault((strength, tick), physical) != physical:
                raise ValueError("neutral marker changed the dynamics")
        if arm == "cut" and tags[strength, dose, tick] != v:
            raise ValueError("neutrality failed")
    return rows


def build(exe):
    subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                    HERE / "competition.cpp", "-o", exe], check=True)


def trial(exe, seed):
    data = subprocess.check_output([exe], input=f"{seed}\n", text=True)
    return validate(seed, list(csv.reader(data.splitlines())))


def run(output, jobs):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "competition"
        build(exe)
        with output.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for i, block in enumerate(pool.map(lambda s: trial(exe, s), SEEDS), 1):
                writer.writerows(block)
                f.flush()
                print(i, "of", len(SEEDS), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2, choices=(1, 2))
    args = p.parse_args()
    run(args.output, args.jobs)
