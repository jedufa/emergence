"""Does the larger memory ceiling help with a seven-tick cue?"""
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
from examples.research.duet.experience.unforced.study import OUTPUT, exact

HEADER = ("seed cap phase part start "+OUTPUT).split()
KEYS = [3440000009+47111*i for i in range(48)]


def schedule(cap, solo):
    phases = ("hard",) if cap == 6 or solo else ("repeat", "zero", "target", "older", "hard")
    return ([("source", i) for i in range(1, 25)] +
            [(phase, i) for phase in phases for i in range(1, 5)])


def validate(key, rows, solo=False):
    stages = schedule(key[1], solo)
    if len(rows) != len(stages):
        raise ValueError("case length")
    data = {}
    for (phase, part), r in zip(stages, rows):
        if len(r) != len(HEADER) or r[:4] != list(map(str, (*key, phase, part))):
            raise ValueError("incorrect key")
        v = dict(zip(HEADER[4:], map(int, r[4:])))
        source = phase == "source"
        prior = (data[phase, part-1] if part > 1 else None if source else data["source", 24])
        start = prior["start"]+prior["ticks"] if prior else 0
        limit = 2400 if source else 3600
        t, a, b = v["ticks"], v["active"], v["births"]
        if not (min(v.values()) >= 0 and v["start"] == start and t <= limit and a <= 512
                and bool(t) == bool(prior["active"] if prior else 256) and (not a or t == limit)
                and t <= v["decisions"] <= 512*t and v["breeders"] <= b
                and v["deep"] <= v["wide"] <= a <= v["power"] <= key[1]*a
                and v["oldest"] <= v["largest"] <= key[1] and v["max_birth"] <= key[1]
                and v["additions"] <= v["up_attempts"] and v["deletions"] <= v["down_attempts"]
                and v["up_attempts"]+v["down_attempts"] <= 2*b
                and (t or not any(v[k] for k in HEADER[5:]))):
            raise ValueError("inconsistent growth")
        if not (v["favors"]+v["avoids"]+v["same"] == v["probes"]
                and v["favors"]+v["avoids"] <= v["different"] <= v["probes"]-v["weak"]
                and v["probes"] <= v["checks"] <= v["decisions"]
                and (key[1] > 6 or not (v["deep"] or v["different"] or v["wide"]))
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

        def one(key):
            text = subprocess.check_output([exe], input=f"{key[0]} {key[1]} {int(solo)}\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            validate(key, rows, solo)
            return rows

        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for i, rows in enumerate(pool.map(one, keys), 1):
                writer.writerows(rows)
                out.flush()
                if i % 2 == 0:
                    print(f"{i}/{len(keys)} validated in {time.monotonic()-start:.1f}s",
                          file=sys.stderr, flush=True)


def decode(path, keys, solo=False):
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("invalid header")
        for key in keys:
            yield key, validate(key, [next(reader, []) for _ in schedule(key[1], solo)], solo)
        if next(reader, None) is not None:
            raise ValueError("trailing records")


def effects(data):
    def live(s, phase):
        c = 6 if phase == "six" else 12
        return data[s, c]["hard" if c == 6 else phase, 4]["active"] > 0

    def sign(s):
        return sum(d["favors"]-d["avoids"] for d in (data[s, 12]["source", i] for i in (22, 23, 24)))

    for a, b in (("hard", "six"), ("hard", "repeat"), ("hard", "zero"),
                 ("hard", "target"), ("older", "target"), ("positive", "negative")):
        if a == "positive":
            pairs = [(sign(s) > 0, sign(s) < 0) for s in KEYS]
        else:
            pairs = [(live(s, a), live(s, b)) for s in KEYS]
        wins, losses = pairs.count((True, False)), pairs.count((False, True))
        p = exact(wins, losses)
        yield dict(first=a, second=b, left=sum(x for x, _ in pairs), right=sum(y for _, y in pairs),
                   wins=wins, losses=losses, ties=len(KEYS)-wins-losses, exact_p=p, family_p=min(1., p*6))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--one", type=int, choices=range(len(KEYS)), metavar="INDEX")
    cli.add_argument("--cap", choices=(6, 12), type=int, default=12)
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = cli.parse_args()
    solo = args.one is not None
    if not solo and args.cap != 12:
        cli.error("--cap requires --one")
    keys = [(KEYS[args.one], args.cap)] if solo else [(k, c) for k in KEYS for c in (6, 12)]
    if not args.check:
        run(args.output, keys, args.jobs, solo)
    data = dict(decode(args.output, keys, solo))
    if solo:
        print(keys[0], data[keys[0]]["hard", 4]["active"])
    else:
        results = list(effects(data))
        writer = csv.DictWriter(sys.stdout, results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
