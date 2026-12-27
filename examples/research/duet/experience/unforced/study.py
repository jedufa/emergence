"""Replay a single trajectory or run the fixed panel. Python 3.10+ and g++."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from math import comb, sqrt
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if __package__:
    from ..growth.pilot import OUTPUT
else:
    sys.path.insert(0, str(HERE.parent/"growth"))
    from pilot import OUTPUT

HEADER = ("seed arm phase part start first_birth first_descendant first_wide first_deep "
          "founder_pairs generations " + OUTPUT).split()
KEYS = [3000000019+8191*i for i in range(1024)]
ARMS = ("free", "recent", "one", "bare")
CASE = 2001120458  # single known survivor in the 64-origin diagnostic
EXTRA = ("short", "mild", "target", "older")
NAMES = ("any_birth", "grandchild", "established", "trained", "versus_bare",
         "versus_one", "versus_recent", "versus_short", "versus_target", "older_vs_target")


def schedule(solo=False):
    for arm in (("free",) if solo else ARMS):
        for i in range(1, 25):
            yield arm, "source", i
        for phase in ((EXTRA if not solo and arm == "free" else ()) + ("hard",)):
            for i in range(1, 5):
                yield arm, phase, i


def validate(seed, rows, solo=False):
    if len(rows) != len(list(schedule(solo))):
        raise ValueError("incomplete origin")
    data = {}
    for (arm, phase, part), r in zip(schedule(solo), rows):
        if len(r) != len(HEADER) or r[:4] != [str(seed), arm, phase, str(part)]:
            raise ValueError("incorrect identity or row order")
        v = dict(zip(HEADER[4:], map(int, r[4:])))
        source = phase == "source"
        prior = (data[arm, phase, part-1] if part > 1 else
                 (None if source else data[arm, "source", 24]))
        old_time = prior["start"]+prior["ticks"] if prior else 0
        t, a, b = v["ticks"], v["active"], v["births"]
        limit = 2400 if source else 3600
        if not (min(v.values()) >= 0 and v["start"] == old_time and 0 <= t <= limit
                and (not a or t == limit) and bool(t) == bool(prior["active"] if prior else 256)
                and v["breeders"] <= b and t <= v["decisions"] <= 512*t
                and a <= 512 and a <= (prior["active"] if prior else 256)+b
                and v["good"]+v["bad"] <= v["gathers"] <= v["decisions"]
                and v["risk"] <= v["decisions"] and v["altered"] <= v["decisions"]
                and v["deep"] <= v["wide"] <= a and a <= v["power"] <= 6*a
                and v["oldest"] <= v["largest"] <= 6 and v["max_birth"] <= 6
                and v["additions"] <= v["up_attempts"] and v["deletions"] <= v["down_attempts"]
                and v["up_attempts"] + v["down_attempts"] <= 2*b
                and v["probes"] <= v["checks"] <= v["decisions"]
                and v["favors"]+v["avoids"]+v["same"] == v["probes"]
                and v["favors"]+v["avoids"] <= v["different"] <= v["probes"]-v["weak"]):
            raise ValueError("invalid demographic or observation counters")
        if not t and any(map(int, r[11:])):
            raise ValueError("nonzero measurements after extinction")
        for name in HEADER[5:9]:
            if v[name] > old_time+t or (prior and prior[name] and v[name] != prior[name]):
                raise ValueError("inconsistent timestamp")
        intact = arm != "recent" and phase in ("source", "hard", "mild")
        if (v["generations"] < (prior["generations"] if prior else 0)
                or bool(v["generations"]) != bool(v["first_birth"])
                or (v["generations"] >= 2) != bool(v["first_descendant"])
                or (v["first_deep"] and not 0 < v["first_wide"] <= v["first_deep"])
                or (arm == "one" and (v["wide"] or v["first_wide"] or v["different"]))
                or (v["altered"] if intact else v["checks"])):
            raise ValueError("inconsistent genealogy or intervention")
        data[arm, phase, part] = v
    return data


def build(path):
    exe = Path(path)/"one"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                    "-DDUET_UNITS=2", HERE/"one.cpp", "-o", exe], check=True)
    return exe


def one(exe, seed, solo=False):
    output = subprocess.check_output([exe], input=f"{seed} {int(solo)}\n", text=True)
    rows = list(csv.reader(output.splitlines()))
    validate(seed, rows, solo)
    return rows


def run(path, keys, jobs=1, solo=False):
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as out:
        exe = build(work)
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for i, rows in enumerate(pool.map(lambda seed: one(exe, seed, solo), keys), 1):
                writer.writerows(rows)
                out.flush()
                if i % 16 == 0 or i == len(keys):
                    print(f"{i}/{len(keys)} matched origins in {time.monotonic()-start:.1f}s",
                          file=sys.stderr, flush=True)


def decode(path, keys, solo=False):
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("wrong header")
        for seed in keys:
            rows = [next(reader, []) for _ in schedule(solo)]
            yield seed, validate(seed, rows, solo)
        if next(reader, None) is not None:
            raise ValueError("unexpected extra records")


def events(data):
    def flag(arm, where, which="active"):
        return int(data[arm, where, 24 if where == "source" else 4][which] > 0)

    def alive(arm):
        return flag(arm, "hard")

    def init(arm, attr):
        return int(data[arm, "source", 1][attr] > 0)

    f, b = "free", "bare"
    return [
        (init(f, "births"), init(b, "births")),
        (init(f, "first_descendant"), init(b, "first_descendant")),
        (init(f, "active"), init(b, "active")),
        (flag(f, "source"), flag(b, "source")),
        (alive(f), alive(b)),
        (alive(f), alive("one")),
        (alive(f), alive("recent")),
        (alive(f), flag(f, "short")),
        (alive(f), flag(f, "target")),
        (flag(f, "older"), flag(f, "target")),
    ]


def exact(wins, losses):
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses)+1))
    return min(1.0, 2*tail/(1 << n))


def bounds(k, n):
    z = 1.959963984540054
    p = k/n
    denom = 1+z*z/n
    mid = (p+z*z/(2*n))/denom
    half = z*sqrt((p*(1-p)+z*z/(4*n))/n)/denom
    return max(0, mid-half), min(1, mid+half)


def effects(path):
    pairs = [events(data) for _, data in decode(path, KEYS)]
    results = []
    for name, vector in zip(NAMES, zip(*pairs)):
        first, second = map(sum, zip(*vector))
        wins, losses = vector.count((1, 0)), vector.count((0, 1))
        p = exact(wins, losses)
        lo, hi = bounds(first, len(vector))
        results.append(dict(name=name, n=len(vector), first=first, second=second,
                            first_lower=lo, first_upper=hi, wins=wins, losses=losses,
                            ties=len(vector)-wins-losses, exact_p=p,
                            family_p=min(1., p*len(NAMES))))
    return results


def report(path):
    rows = effects(path)
    writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def describe(path, seed):
    data = list(decode(path, [seed], True))[0][1]
    final = data["free", "hard", 4]
    print(f"Seed {seed}. One continuous world with 256 randomly initialized founders.")
    print("First completed tick of birth, nonfounder parent, wider circuit, longer path")
    print(*(final[n] for n in HEADER[5:9]))
    print("Completed ticks, births, longest ancestry, terminal population")
    print(sum(v["ticks"] for v in data.values()), sum(v["births"] for v in data.values()),
          final["generations"], final["active"])
    print("SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=1, choices=range(1, 9))
    cli.add_argument("--check", action="store_true")
    pick = cli.add_mutually_exclusive_group()
    pick.add_argument("--one", type=int, choices=range(len(KEYS)), metavar="INDEX")
    pick.add_argument("--discovery", action="store_true", help="selected pilot survivor alone")
    pick.add_argument("--diagnose", action="store_true", help="selected pilot with counterfactuals")
    args = cli.parse_args()
    single = args.one is not None or args.discovery
    keys = [KEYS[args.one]] if args.one is not None else (
        [CASE] if args.discovery or args.diagnose else KEYS)
    if not args.check:
        run(args.output, keys, args.jobs, single)
    if single:
        describe(args.output, keys[0])
    elif args.diagnose:
        data = list(decode(args.output, keys))[0][1]
        for (arm, phase, part), row in data.items():
            if part == (24 if phase == "source" else 4):
                print(arm, phase, row["active"], row["generations"])
    else:
        report(args.output)
