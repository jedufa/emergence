"""Choose inherited changes at birth before observing the descendants."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
from examples.research.duet.experience.unforced.study import OUTPUT, exact

KEYS = [3670000003+7919*i for i in range(32)]
ARMS = ("intact", "first", "repeated")
TARGET = "birth_step uid address side old now with without".split()
COUNTS = "eligible prevented children transfers decisions_seen flips first_flip copies".split()
HEADER = "seed arm part start".split()+TARGET+COUNTS+OUTPUT.split()


def validate(key, rows):
    seed, arm = key
    if len(rows) != 28:
        raise ValueError("incomplete trajectory")
    data = []
    end, births, alive = 0, 0, 256
    last = dict.fromkeys(TARGET+COUNTS, 0)
    for part, row in enumerate(rows, 1):
        if len(row) != len(HEADER) or row[:3] != [str(seed), arm, str(part)]:
            raise ValueError("invalid identity, row width or order")
        v = dict(zip(HEADER[3:], map(int, row[3:])))
        if any(value < 0 for name, value in v.items() if name not in ("old", "now", "without")):
            raise ValueError("unexpected negative field")
        duration = 2400 if part <= 24 else 3600
        t, a, b = v["ticks"], v["active"], v["births"]
        if not (v["start"] == end and t <= duration and (not a or t == duration)
                and bool(t) == bool(alive) and a <= min(512, alive+b) and v["breeders"] <= b
                and t <= v["decisions"] <= 512*t and v["good"]+v["bad"] <= v["gathers"] <= v["decisions"]
                and v["deep"] <= v["wide"] <= a and v["power"] <= 6*a
                and v["oldest"] <= v["largest"] <= 6 and v["max_birth"] <= 6
                and v["additions"] <= v["up_attempts"] and v["deletions"] <= v["down_attempts"]
                and v["up_attempts"]+v["down_attempts"] <= 2*b
                and v["probes"] <= v["checks"] <= v["decisions"] and not v["altered"]
                and v["favors"]+v["avoids"]+v["same"] == v["probes"]
                and v["favors"]+v["avoids"] <= v["different"] <= v["probes"]-v["weak"]
                and (t or not any(v[k] for k in OUTPUT.split()))):
            raise ValueError("invalid window or demographic counts")
        prevented = {"intact": 0, "first": min(1, v["eligible"]), "repeated": v["eligible"]}[arm]
        if not (v["prevented"] == prevented
                and 0 <= v["eligible"]-last["eligible"] <= (min(b, v["point_changes"]) if part <= 24 else 0)
                and 0 <= v["children"]-last["children"] <= b
                and 0 <= v["transfers"]-last["transfers"] <= 2*b
                and 0 <= v["copies"] <= 2*a
                and 0 <= v["flips"]-last["flips"] <= v["decisions_seen"]-last["decisions_seen"] <= t
                and (not last["first_flip"] or v["first_flip"] == last["first_flip"])):
            raise ValueError("invalid intervention or carrier counts")
        if not v["eligible"]:
            if any(v[k] for k in TARGET+COUNTS):
                raise ValueError("recorded an unselected carrier")
        else:
            if last["eligible"]:
                if any(v[k] != last[k] for k in TARGET):
                    raise ValueError("target changed within a trajectory")
            elif not (end < v["birth_step"] <= end+t
                      and births+256 < v["uid"] <= births+b+256):
                raise ValueError("target was not born in its stated window")
            if not (v["address"] < 90 and v["side"] < 2 and abs(v["old"]-v["now"]) == 1
                    and max(abs(v["old"]), abs(v["now"])) <= 3
                    and 1 <= v["with"] <= 6 and -6 <= v["without"] <= 0
                    and bool(v["flips"]) == bool(v["first_flip"])
                    and 1 <= v["decisions_seen"] <= min(72000, end+t+1)-v["birth_step"]
                    and (not v["first_flip"] or v["birth_step"] < v["first_flip"]
                         <= v["birth_step"]+v["decisions_seen"])
                    and v["copies"] <= 1+v["transfers"]):
                raise ValueError("invalid point change or decision time")
        last = v
        alive, births, end = a, births+b, end+t
        data.append(v)
    return data


def paired(data):
    if set(data) != set(ARMS):
        raise ValueError("missing matched arm")
    for reference, *others in zip(*(data[arm] for arm in ARMS)):
        for other in others:
            if any(other[k] != reference[k] for k in TARGET):
                raise ValueError("the arms selected different births")
            if not reference["uid"] and reference != other:
                raise ValueError("different pre-selection histories")
    return data


def decode(path, seeds=KEYS):
    with path.open(newline="") as stream:
        r = csv.reader(stream)
        if next(r, None) != HEADER:
            raise ValueError("invalid header")
        for seed in seeds:
            yield seed, paired({arm: validate((seed, arm), [next(r, []) for _ in range(28)])
                                for arm in ARMS})
        if next(r, None) is not None:
            raise ValueError("extra rows")


def run(path, seeds, jobs):
    t = time.monotonic()
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as f:
        exe = Path(work)/"panel"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"panel.cpp", "-o", exe], check=True)

        def one(key):
            seed, arm = key
            text = subprocess.check_output([exe], input=f"{seed} {ARMS.index(arm)}\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            validate(key, rows)
            return rows

        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        keys = [(seed, arm) for seed in seeds for arm in ARMS]
        with ThreadPoolExecutor(jobs) as pool:
            for n, rows in enumerate(pool.map(one, keys), 1):
                writer.writerows(rows)
                f.flush()
                if n % 3 == 0:
                    print(f"{n}/{len(keys)} validated in {time.monotonic()-t:.1f}s",
                          file=sys.stderr, flush=True)


def outcomes(data):
    windows = data[21:24]
    probes = sum(v["probes"] for v in windows)
    signed = sum(v["favors"]-v["avoids"] for v in windows)
    return {"survival": int(data[-1]["active"] > 0),
            "response": Fraction(signed, probes or 1)}


def effects(panel):
    for outcome in ("survival", "response"):
        for arm in ARMS[1:]:
            left = [outcomes(d["intact"])[outcome] for _, d in panel]
            right = [outcomes(d[arm])[outcome] for _, d in panel]
            wins = sum(a > b for a, b in zip(left, right))
            losses = sum(a < b for a, b in zip(left, right))
            p = exact(wins, losses)
            n = len(panel)
            yield dict(outcome=outcome, comparison=arm, origins=n, intact=float(sum(left)/n),
                       compared=float(sum(right)/n), wins=wins, losses=losses,
                       ties=n-wins-losses, exact_p=p, family_p=min(1., 4*p))


def carriers(panel):
    for seed, d in panel:
        for arm in ARMS:
            mild, final = d[arm][23], d[arm][-1]
            yield {"seed": seed, "arm": arm,
                   **{k: final[k] for k in TARGET+COUNTS},
                   "mild_copies": mild["copies"], "mild_alive": mild["active"],
                   "final_alive": final["active"], "end": final["start"]+final["ticks"],
                   "probes": sum(v["probes"] for v in d[arm][21:24]),
                   "response": float(outcomes(d[arm])["response"])}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--read", action="store_true", help="verify an existing CSV instead of simulating")
    cli.add_argument("--carriers", action="store_true", help="print per-arm summaries instead of contrasts")
    cli.add_argument("--one", choices=range(32), type=int, metavar="INDEX", help="one matched origin")
    args = cli.parse_args()
    seeds = KEYS if args.one is None else [KEYS[args.one]]
    if not args.read:
        run(args.path, seeds, args.jobs)
    panel = list(decode(args.path, seeds))
    rows = list(carriers(panel) if args.carriers else effects(panel))
    writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
