"""Reproduce the clock removal and irregular-hazard comparison on W32."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.empty import study as empty
from examples.research.duet.experience.unforced.study import exact

SEEDS = [3810000011 + 10007*i for i in range(32)]
ARMS = ("masked", "clock")
HEADER = ["seed", "arm", *empty.HEADER[2:]]
EXTRA = {"masked": ("short", "zero", "third", "fourth"), "clock": ("short",)}


def schedule(arm, solo=False):
    return ([("source", i) for i in range(1, 25)] +
            [(phase, i) for phase in (() if solo else EXTRA[arm]) + ("hard",)
             for i in range(1, 5)])


def validate(key, rows, solo=False):
    seed, arm = key
    expected = schedule(arm, solo)
    if len(rows) != len(expected):
        raise ValueError("incomplete trajectory")
    for (phase, i), row in zip(expected, rows):
        if len(row) != len(HEADER) or row[:4] != [str(seed), arm, phase, str(i)]:
            raise ValueError("wrong identity or order")
        r = dict(zip(HEADER[4:], map(int, row[4:])))
        if not (r["good"]+r["bad"] <= r["gathers"] <= r["decisions"]
                and r["risk"] <= r["decisions"] and r["altered"] <= r["decisions"]
                and r["probes"] <= r["checks"] <= r["decisions"]
                and r["max_birth"] <= 6):
            raise ValueError("invalid action or mutation counts")
    # Same census and probe definitions as empty/alternating, with several
    # independent late restrictions. Check each from its own source boundary.
    data = {}
    for branch in ((None,) if solo else EXTRA[arm]):
        view = [[r[0], "alternating", "short" if r[2] == branch else r[2], *r[3:]]
                for r in rows if r[2] in ("source", "hard", branch)]
        for (phase, i), v in empty.validate((seed, "alternating"), view, solo).items():
            data[branch if phase == "short" else phase, i] = v
    return data


def build(path):
    exe = Path(path)/"aperiodic"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                    "-DDUET_UNITS=2", HERE/"world.cpp", "-o", exe], check=True)
    return exe


def keys():
    return [(s, a) for s in SEEDS for a in ARMS]


def run(path, cases, jobs=1, solo=False):
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as out:
        exe = build(work)

        def one(key):
            text = subprocess.check_output([exe], input=f"{key[0]} {key[1]} {int(solo)}\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            validate(key, rows, solo)
            return rows

        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for i, rows in enumerate(pool.map(one, cases), 1):
                writer.writerows(rows)
                out.flush()
                if i % 2 == 0 or i == len(cases):
                    print(f"{i}/{len(cases)} trajectories in {time.monotonic()-start:.1f}s",
                          file=sys.stderr, flush=True)


def decode(path, cases, solo=False):
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("wrong header")
        for key in cases:
            rows = [next(reader, []) for _ in schedule(key[1], solo)]
            yield key, validate(key, rows, solo)
        if next(reader, None) is not None:
            raise ValueError("trailing data")


def response(panel):
    windows = [panel["source", i] for i in range(22, 25)]
    return (sum(w["favors"]-w["avoids"] for w in windows) /
            (sum(w["probes"] for w in windows) or 1))


def effects(path):
    d = dict(decode(path, keys()))

    def alive(seed, arm, phase="hard"):
        return int(d[seed, arm][phase, 4]["active"] > 0)

    comparisons = {}
    for s in SEEDS:
        m, c = ARMS
        for label, x, y in (
            ("masked_short", alive(s, m), alive(s, m, "short")),
            ("masked_zero", alive(s, m), alive(s, m, "zero")),
            ("masked_third", alive(s, m), alive(s, m, "third")),
            ("masked_response", response(d[s, m]), 0),
            ("fourth_third", alive(s, m, "fourth"), alive(s, m, "third")),
            ("clock_short", alive(s, c), alive(s, c, "short")),
            ("clock_masked", alive(s, c), alive(s, m)),
        ):
            comparisons.setdefault(label, []).append((x, y))
    for label, pairs in comparisons.items():
        n = len(pairs)
        wins = sum(x > y for x, y in pairs)
        losses = sum(x < y for x, y in pairs)
        p = exact(wins, losses)
        yield dict(test=label, n=n, first_mean=sum(x for x, _ in pairs)/n,
                   second_mean=sum(y for _, y in pairs)/n, wins=wins, losses=losses,
                   ties=n-wins-losses, exact_p=p, family_p=min(1., p*len(comparisons)))


def report(path):
    rows = list(effects(path))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=range(1, 17))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--one", type=int, choices=range(len(SEEDS)), metavar="INDEX")
    group.add_argument("--check", action="store_true")
    cli.add_argument("--arm", choices=ARMS, default=ARMS[0], help="arm for --one")
    args = cli.parse_args()
    if args.one is not None:
        run(args.output, [(SEEDS[args.one], args.arm)], solo=True)
    else:
        if not args.check:
            run(args.output, keys(), jobs=args.jobs)
        report(args.output)
