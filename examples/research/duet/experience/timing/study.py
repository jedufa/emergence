"""Condition on every constant-0 and constant-1 source alive at 57,600."""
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

HEADER = ("seed constant phase part start born generations "+OUTPUT).split()
with (HERE/"cases.csv").open(newline="") as stream:
    KEYS = [(int(r["seed"]), int(r["constant"])) for r in csv.DictReader(stream)]
PHASES = dict(source=None, same="source", same_block="same", same_parity="same",
              switch="source", short="switch", target="switch", switch_block="switch", switch_parity="switch")
PAIRS = [("switch_parity", "same_parity"), ("same_block", "switch_block"),
         ("switch_parity", "short"), ("switch_parity", "target")]


def schedule(solo):
    return [(phase, i) for phase in PHASES
            if not solo or phase in ("source", "switch", "switch_parity")
            for i in range(1, 25 if phase in ("source", "same", "switch") else 5)]


def validate(key, rows, solo=False):
    if len(rows) != len(schedule(solo)):
        raise ValueError("case length")
    data = {}
    for (phase, part), r in zip(schedule(solo), rows):
        if len(r) != len(HEADER) or r[:4] != list(map(str, (*key, phase, part))):
            raise ValueError("incorrect key")
        v = dict(zip(HEADER[4:], map(int, r[4:])))
        prior = (data[phase, part-1] if part > 1 else None if phase == "source" else data[PHASES[phase], 24])
        start = prior["start"]+prior["ticks"] if prior else 0
        limit = 2400 if phase in ("source", "same", "switch") else 3600
        t, a, b = v["ticks"], v["active"], v["births"]
        if not (min(v.values()) >= 0 and v["start"] == start and t <= limit and a <= 512
                and bool(t) == bool(prior["active"] if prior else 256) and (not a or t == limit)
                and t <= v["decisions"] <= 512*t and v["breeders"] <= b
                and v["born"] == (prior["born"] if prior else 0)+b
                and (prior["generations"] if prior else 0) <= v["generations"] <= v["born"]
                and v["deep"] <= v["wide"] <= a <= 512 and v["power"] <= 6*a
                and v["oldest"] <= v["largest"] <= 6 and v["max_birth"] <= 6
                and v["up_attempts"]+v["down_attempts"] <= 2*b
                and (t or not any(v[k] for k in HEADER[7:]))):
            raise ValueError("inconsistent growth")
        if not (v["favors"]+v["avoids"]+v["same"] == v["probes"]
                and v["favors"]+v["avoids"] <= v["different"] <= v["probes"]-v["weak"]
                and v["probes"] <= v["checks"] <= v["decisions"]
                and (not v["checks"] if phase in ("short", "target") else not v["altered"])):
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
                print(f"{i}/{len(keys)} validated in {time.monotonic()-start:.1f}s",
                      file=sys.stderr, flush=True)


def decode(path, keys, solo=False):
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("invalid header")
        for key in keys:
            yield key, validate(key, [next(reader, []) for _ in schedule(solo)], solo)
        if next(reader, None) is not None:
            raise ValueError("trailing records")


def compare(data, prior):
    found = []
    with prior.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["phase"] != "source":
                continue
            key = int(r["seed"]), int(r["constant"])
            if int(r["part"]) == 24 and int(r["active"]):
                found.append(key)
            if key in data:
                row = data[key]["source", int(r["part"])]
                if any(int(r[k]) != v for k, v in row.items()):
                    raise ValueError("different source measurements")
    if found != KEYS or len(set(k for k, v in found)) != 24:
        raise ValueError("changed origin set")


def effects(data):
    for a, b in PAIRS:
        pairs = [(r[a, 4]["active"] > 0, r[b, 4]["active"] > 0) for r in data.values()]
        wins, losses = pairs.count((True, False)), pairs.count((False, True))
        p = exact(wins, losses)
        yield dict(first=a, second=b, n=len(data), left=sum(x for x, _ in pairs),
                   right=sum(y for _, y in pairs), wins=wins, losses=losses,
                   ties=len(data)-wins-losses, exact_p=p, family_p=min(1., p*len(PAIRS)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--one", type=int, choices=range(len(KEYS)), metavar="INDEX")
    cli.add_argument("--against", type=Path, help="verify the original bias.csv sources")
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    args = cli.parse_args()
    solo = args.one is not None
    keys = [KEYS[args.one]] if solo else KEYS
    if not args.check:
        run(args.output, keys, args.jobs, solo)
    data = dict(decode(args.output, keys, solo))
    if args.against:
        compare(data, args.against)
    if solo:
        print(keys[0], data[keys[0]]["switch_parity", 4]["active"])
    else:
        results = list(effects(data))
        writer = csv.DictWriter(sys.stdout, results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
