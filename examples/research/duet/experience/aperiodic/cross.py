"""Cross irregular one- and two-step exposure with independent future schedules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.aperiodic import garden, study

ORDER = ("one", "two")
PROBES = "eligible older_only newer_only both".split()
HEADER = ["seed", "exposure", "phase", "part", *PROBES, *study.HEADER[4:]]


def keys():
    return [(s, a) for s in study.SEEDS for a in ORDER]


def schedule(future):
    return ([("source", i) for i in range(1, 25)] +
            [(phase, i) for phase in (ORDER if future == "both" else (future,))
             for i in range(1, 5)])


def validate(key, rows, future="both", reference=None):
    seed, exposure = key
    expected = schedule(future)
    if len(rows) != len(expected):
        raise ValueError("incomplete trajectory")
    for (phase, i), row in zip(expected, rows):
        if len(row) != len(HEADER) or row[:4] != [str(seed), exposure, phase, str(i)]:
            raise ValueError("wrong identity or order")
        n, older, newer, both = map(int, row[4:8])
        active = int(row[HEADER.index("active")])
        if not (min(older, newer, both) >= 0 and older+newer+both <= n <= active
                and (not n or phase == "source" and i >= 22)):
            raise ValueError("invalid matched decisions")
    # Normalize each uninterrupted arm in turn. Use the same validators as
    # the clock comparison and verify every earlier measurement of exposure 2.
    data = {}
    for branch in ORDER if future == "both" else (future,):
        view = [[r[0], "masked", "hard" if r[2] == branch else r[2], r[3], *r[8:]]
                for r in rows if r[2] in ("source", branch)]
        for (phase, i), v in study.validate((seed, "masked"), view, solo=True).items():
            if reference is not None and exposure == "two" and phase == "source":
                if v != reference[seed, "masked"][phase, i]:
                    raise ValueError("source diverges from original masked arm")
            data[branch if phase == "hard" else phase, i] = v
    for (phase, part), r in zip(expected, rows):
        data[phase, part].update(zip(PROBES, map(int, r[4:8])))
    return data


def run(path, cases, jobs=1, future="both", reference=None):
    start = time.monotonic()
    with ExitStack() as stack:
        work = stack.enter_context(tempfile.TemporaryDirectory())
        out = stack.enter_context(path.open("x", newline=""))
        if future == "both":
            assay = path.with_name(path.stem+"-garden.csv")
            second = csv.writer(stack.enter_context(assay.open("x", newline="")), lineterminator="\n")
            second.writerow(garden.HEADER)
        exe = Path(work)/"cross"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"cross.cpp", "-o", exe], check=True)

        def one(key):
            side = Path(work)/f"{key[0]}-{key[1]}.csv"
            args = [exe, side] if future == "both" else [exe]
            text = subprocess.check_output(args, input=f"{key[0]} {key[1]} {future}\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            data = validate(key, rows, future, reference)
            counts = []
            if future == "both":
                counts = list(csv.reader(side.read_text().splitlines()))
                garden.validate(key, counts, data["source", 24]["active"])
            return rows, counts

        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for i, (rows, counts) in enumerate(pool.map(one, cases), 1):
                if counts:
                    second.writerows(counts)
                writer.writerows(rows)
                out.flush()
                if i % 2 == 0 or i == len(cases):
                    print(f"{i}/{len(cases)} trajectories in {time.monotonic()-start:.1f}s",
                          file=sys.stderr, flush=True)


def decode(path, cases, future="both", reference=None):
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("wrong header")
        for key in cases:
            rows = [next(reader, []) for _ in schedule(future)]
            yield key, validate(key, rows, future, reference)
        if next(reader, None) is not None:
            raise ValueError("trailing data")


def response(panel):
    windows = [panel["source", i] for i in range(22, 25)]
    return Fraction(sum(w["older_only"] - w["newer_only"] for w in windows),
                    sum(w["eligible"] for w in windows) or 1)


def contrasts(first, second):
    (a, b), (c, d) = [
        [int(panel[phase, 4]["active"] > 0) for phase in ORDER]
        for panel in (first, second)]
    x, y = response(first), response(second)
    return dict(one_future=a-c, two_future=d-b, matched=a+d-b-c,
                preference_shift=y-x, older_two=y, newer_one=-x)


def effects(path, reference):
    d = dict(decode(path, keys(), reference=reference))
    rows = [contrasts(d[s, "one"], d[s, "two"]) for s in study.SEEDS]
    for label in rows[0]:
        points = [row[label] for row in rows]
        wins = sum(x > 0 for x in points)
        losses = sum(x < 0 for x in points)
        p = study.exact(wins, losses)
        yield dict(test=label, n=len(points), mean=float(sum(points)/len(points)),
                   wins=wins, losses=losses, ties=len(points)-wins-losses,
                   exact_p=p, family_p=min(1., p*len(rows[0])))


def report(path, reference):
    rows = list(effects(path, reference))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--against", type=Path, help="first panel, mandatory except for --one")
    cli.add_argument("--jobs", type=int, default=2, choices=range(1, 17))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--one", type=int, choices=range(len(study.SEEDS)), metavar="INDEX")
    group.add_argument("--check", action="store_true")
    cli.add_argument("--initial", choices=ORDER, default="two", help="exposure for --one")
    cli.add_argument("--future", choices=ORDER, default="two", help="future for --one")
    args = cli.parse_args()
    if args.one is not None:
        run(args.output, [(study.SEEDS[args.one], args.initial)], future=args.future)
    else:
        if not args.against:
            cli.error("a complete cross-over panel requires --against")
        base = dict(study.decode(args.against, study.keys()))
        if not args.check:
            run(args.output, keys(), jobs=args.jobs, reference=base)
        report(args.output, base)
