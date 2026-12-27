"""Vary only feature 0 at scoring on the exact native founder row."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal, localcontext
from math import comb
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.empty import study as e

KEYS = [3300000041+32771*i for i in range(2048)]
GAINS = (32, 1, 0)
HEADER = ["seed", "constant", *e.HEADER[2:12], "first_birth", "first_descendant", "generations", *e.HEADER[12:]]
CONTRASTS = [(i, j, name) for name in ("grandchild", "established", "survived")
             for i, j in ((0, 32), (1, 32), (0, 1))] + [(i, i, "short") for i in (0, 1)]


def validate(seed, rows, solo=-1):
    gains = GAINS if solo == -1 else (solo,)
    schedule = e.schedule(solo != -1)
    n = len(schedule)
    if len(rows) != n*len(gains):
        raise ValueError("case length")
    output = {}
    for ix, gain in enumerate(gains):
        subset = rows[ix*n:(ix+1)*n]
        if any(len(r) != len(HEADER) for r in subset):
            raise ValueError("row width")
        data = e.validate((seed, str(gain)), [r[:12]+r[15:] for r in subset], solo != -1)
        for key, r in zip(schedule, subset):
            phase, part = key
            v = data[key]
            v.update(zip(HEADER[12:15], map(int, r[12:15])))
            prev = (data[phase, part-1] if part > 1 else
                    None if phase == "source" else data["source", 24])
            for name in HEADER[12:14]:
                old = prev[name] if prev else 0
                t = v[name]
                if (old and t != old) or (not old and t and not v["start"] < t <= v["start"]+v["ticks"]):
                    raise ValueError("wrong first birth or grandchild time")
            if not (bool(v["first_birth"]) == bool(v["born"]) == bool(v["generations"])
                    and (v["generations"] >= 2) == bool(v["first_descendant"])
                    and (not v["first_descendant"] or v["first_descendant"] > v["first_birth"])
                    and (prev["generations"] if prev else 0) <= v["generations"] <= v["born"]):
                raise ValueError("invalid descent")
        first, end = data["source", 1], data["hard", 4]
        output[gain] = dict(grandchild=first["first_descendant"] > 0, established=first["active"] > 0,
                            survived=end["active"] > 0)
        if solo == -1:
            output[gain]["short"] = data["short", 4]["active"] > 0
    return output


def run(path, keys, jobs=1, solo=-1):
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as out:
        exe = Path(work)/"world"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"world.cpp", "-o", exe], check=True)

        def one(seed):
            text = subprocess.check_output([exe], input=f"{seed} {solo}\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            validate(seed, rows, solo)
            return rows

        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for i, rows in enumerate(pool.map(one, keys), 1):
                writer.writerows(rows)
                out.flush()
                if i % 64 == 0:
                    print(f"{i}/{len(keys)} validated in {time.monotonic()-start:.1f}s",
                          file=sys.stderr, flush=True)


def decode(path, keys, solo=-1):
    n = (len(GAINS) if solo == -1 else 1)*len(e.schedule(solo != -1))
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError("measurements header")
        for seed in keys:
            yield validate(seed, [next(reader, []) for _ in range(n)], solo)
        if next(reader, None) is not None:
            raise ValueError("unexpected extra rows")


def effects(path):
    data = list(decode(path, KEYS))
    for a, b, name in CONTRASTS:
        left = "survived" if name == "short" else name
        pairs = [(r[a][left], r[b][name]) for r in data]
        wins, losses = pairs.count((True, False)), pairs.count((False, True))
        # A two-sided probability can legitimately be smaller than the
        # minimum positive double here. Retain the exponent in the CSV.
        n = wins + losses
        tail = sum(comb(n, k) for k in range(min(wins, losses)+1))
        with localcontext() as ctx:
            ctx.prec = 18
            p = min(Decimal(1), Decimal(2*tail) / Decimal(1 << n))
        yield dict(event=name, first_gain=a, second_gain=b, n=len(data),
                   first=sum(x for x, _ in pairs), second=sum(y for _, y in pairs),
                   wins=wins, losses=losses, ties=len(data)-wins-losses,
                   exact_p=p, family_p=min(Decimal(1), p*len(CONTRASTS)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--one", type=int, choices=range(len(KEYS)), metavar="INDEX")
    cli.add_argument("--constant", type=int, choices=GAINS)
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = cli.parse_args()
    if (args.one is None) != (args.constant is None):
        cli.error("--one and --constant go together")
    keys = KEYS if args.one is None else [KEYS[args.one]]
    solo = -1 if args.constant is None else args.constant
    if not args.check:
        run(args.output, keys, args.jobs, solo)
    if solo != -1:
        print(keys[0], list(decode(args.output, keys, solo))[0])
    else:
        results = list(effects(args.output))
        writer = csv.DictWriter(sys.stdout, results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
