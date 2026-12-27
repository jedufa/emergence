"""What makes the founders viable? Test bare, unforced and prepared W32 controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/"delay"))
from paired import summarize  # noqa: E402

if __package__:
    from ..growth.pilot import OUTPUT
else:
    sys.path.insert(0, str(HERE.parent/"growth"))
    from pilot import OUTPUT

HEADER = ("seed policy low scattered window first_birth first_descendant first_wide first_deep "
          "founder_pairs generations " + OUTPUT).split()
KEYS = [2001000017 + 2113*i for i in range(64)]


def rows_for(seed):
    for p in range(3):
        for low in range(2):
            for scatter in range(2):
                count = 28 if (p < 2 and not low and not scatter) else 1
                for window in range(1, count+1):
                    yield seed, p, low, scatter, window


def check(seed, rows):
    if len(rows) != len(list(rows_for(seed))):
        raise ValueError("wrong number of rows")
    prior = None
    for key, row in zip(rows_for(seed), rows):
        if len(row) != len(HEADER) or row[:5] != list(map(str, key)):
            raise ValueError("wrong condition")
        v = dict(zip(HEADER, map(int, row)))
        part = key[-1]
        if part == 1:
            prior = None
            total = ticks = 0
        total += v["births"]
        ticks += v["ticks"]
        length = 2400 if part <= 24 else 3600
        if not (min(v.values()) >= 0 and v["breeders"] <= v["births"]
                and v["active"] <= 512 and v["ticks"] <= length
                and (not v["active"] or v["ticks"] == length)
                and v["ticks"] <= v["decisions"] <= v["ticks"]*512
                and v["good"]+v["bad"] <= v["gathers"] <= v["decisions"]
                and v["founder_pairs"] <= total and v["generations"] <= ticks
                and bool(v["first_birth"]) == bool(total) == bool(v["generations"])
                and bool(v["first_descendant"]) == (v["generations"] > 1)
                and (v["founder_pairs"] < total) == (v["generations"] > 1)
                and (part > 1 or bool(v["breeders"]) == (v["generations"] > 1))
                and (not v["first_deep"] or 0 < v["first_wide"] <= v["first_deep"])):
            raise ValueError("bad demographics")
        for name in HEADER[5:9]:
            if v[name] > ticks or (prior and prior[name] and v[name] != prior[name]):
                raise ValueError("inconsistent timestamp")
        if prior and (prior["generations"] > v["generations"] or
                      (not prior["active"] and any(map(int, row[11:])))):
            raise ValueError("reversed genealogy or resurrection")
        prior = v
    return rows


def run(path, jobs):
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as out:
        exe = Path(work)/"launch"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                        HERE/"launch.cpp", "-o", exe], check=True)

        def one(seed):
            lines = subprocess.check_output([exe], text=True, input=f"{seed} 1\n").splitlines()
            return check(seed, list(csv.reader(lines)))

        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for rows in pool.map(one, KEYS):
                writer.writerows(rows)
                out.flush()


def load(path):
    data = {}
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("header mismatch")
        for seed in KEYS:
            rows = check(seed, [next(reader, []) for _ in rows_for(seed)])
            data[seed] = {tuple(map(int, r[1:5])): dict(zip(HEADER, map(int, r))) for r in rows}
        if next(reader, None) is not None:
            raise ValueError("trailing data")
    return data


def effects(data):
    vectors = {}
    for low in range(2):
        for scatter in range(2):
            for metric in ("breeders", "active"):
                values = [[float(v[p, low, scatter, 1][metric] > 0) for v in data.values()]
                          for p in range(3)]
                for (i, j, label) in [(1, 0, "unforced_vs_bare"), (2, 1, "forager_vs_unforced")]:
                    name = f"low{low}_scatter{scatter}_{metric}_{label}"
                    vectors[name] = [a-b for a, b in zip(values[i], values[j])]
    return summarize(vectors, seed=20010091)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=1, choices=range(1, 9))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not args.check:
        run(args.output, args.jobs)
    table = effects(load(args.output))
    writer = csv.DictWriter(sys.stdout, table[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
