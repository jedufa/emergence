"""Pair the alternating histories at ceiling 12 with the completed ceiling-6 panel."""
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
from examples.research.duet.experience.growth import study as g
from examples.research.duet.experience.unforced.study import exact

HEADER = ("seed phase part start over6 deep7 silent7 eligible repeat6 zero6 both6 scores6 "
          + g.OUTPUT).split()


def schedule(solo):
    return ([("source", i) for i in range(1, 25)] +
            [(phase, i) for phase in (("hard",) if solo else ("short", "repeat", "zero", "hard"))
             for i in range(1, 5)])


def validate(seed, rows, solo=False):
    if len(rows) != len(schedule(solo)):
        raise ValueError("case length")
    data = {}
    for (phase, part), r in zip(schedule(solo), rows):
        if len(r) != len(HEADER) or r[:3] != [str(seed), phase, str(part)]:
            raise ValueError("incorrect key")
        v = dict(zip(HEADER[3:], map(int, r[3:])))
        source = phase == "source"
        prior = (data[phase, part-1] if part > 1 else None if source else data["source", 24])
        start = prior["start"]+prior["ticks"] if prior else 0
        limit = 2400 if source else 3600
        t, a, b = v["ticks"], v["active"], v["births"]
        if not (min(v.values()) >= 0 and v["start"] == start and t <= limit and a <= 512
                and bool(t) == bool(prior["active"] if prior else 256) and (not a or t == limit)
                and t <= v["decisions"] <= 512*t and v["breeders"] <= b and v["silent7"] <= 2*a
                and v["deep7"] <= v["deep"] <= v["wide"] <= a <= v["power"] <= 12*a
                and v["deep7"] <= v["over6"] <= v["wide"] and v["oldest"] <= v["largest"] <= 12
                and v["max_birth"] <= 12 and v["additions"] <= v["up_attempts"]
                and v["deletions"] <= v["down_attempts"] and v["up_attempts"]+v["down_attempts"] <= 2*b
                and (t or not any(v[k] for k in HEADER[4:]))):
            raise ValueError("inconsistent growth")
        if not (v["both6"] <= min(v["repeat6"], v["zero6"])
                and v["repeat6"]+v["zero6"]-v["both6"] <= min(v["eligible"], v["deep7"])
                and v["repeat6"] <= v["scores6"] <= v["eligible"] <= v["over6"]
                and v["favors"]+v["avoids"]+v["same"] == v["probes"]
                and v["favors"]+v["avoids"] <= v["different"] <= v["probes"]-v["weak"]
                and v["probes"] <= v["checks"] <= v["decisions"]
                and (not v["altered"] if phase in ("source", "hard") else not v["checks"])):
            raise ValueError("incorrect probe counts")
        data[phase, part] = v
    return data


def run(path, keys, jobs=1, solo=False):
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as out:
        exe = Path(work)/"world"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"world.cpp", "-o", exe], check=True)

        def one(seed):
            text = subprocess.check_output([exe], input=f"{seed} {int(solo)}\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            validate(seed, rows, solo)
            return rows

        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for i, rows in enumerate(pool.map(one, keys), 1):
                writer.writerows(rows)
                out.flush()
                print(f"{i}/{len(keys)} validated in {time.monotonic()-start:.1f}s",
                      file=sys.stderr, flush=True)


def decode(path, keys, solo=False):
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("invalid header")
        for seed in keys:
            yield seed, validate(seed, [next(reader, []) for _ in schedule(solo)], solo)
        if next(reader, None) is not None:
            raise ValueError("trailing records")


def effects(path, prior):
    old = g.read(prior)
    keys = g.origins()
    data = dict(decode(path, keys))
    left = [data[k]["hard", 4]["active"] > 0 for k in keys]
    for phase in ("six", "short", "repeat", "zero"):
        if phase == "six":
            right = [old[k, "alternating", "grow"]["hard", 4]["active"] > 0 for k in keys]
        else:
            right = [data[k][phase, 4]["active"] > 0 for k in keys]
        pairs = list(zip(left, right))
        wins, losses = pairs.count((True, False)), pairs.count((False, True))
        p = exact(wins, losses)
        yield dict(control=phase, n=len(keys), hard=sum(left), comparison=sum(right),
                   wins=wins, losses=losses, ties=len(keys)-wins-losses,
                   exact_p=p, family_p=min(1., p*4))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--one", type=int, choices=range(g.N), metavar="INDEX")
    cli.add_argument("--against", type=Path, help="growth/fresh.csv for the paired tests")
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = cli.parse_args()
    solo = args.one is not None
    keys = [g.origins()[args.one]] if solo else g.origins()
    if not args.check:
        run(args.output, keys, args.jobs, solo)
    if not args.against or solo:
        print(sum(row["hard", 4]["active"] > 0 for k, row in decode(args.output, keys, solo)),
              "survived of", len(keys))
    else:
        results = list(effects(args.output, args.against))
        writer = csv.DictWriter(sys.stdout, results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
