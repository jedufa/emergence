"""Variable W32 memory. Run matched trajectories or replay just one."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "delay"))
from paired import summarize  # noqa: E402

if __package__:
    from .pilot import OUTPUT
else:
    from pilot import OUTPUT

N = 64
NEED = {"blocks": 2, "alternating": 3, "cue": 4}
ARMS = ("grow", "cap", "recent")
W = [f"w{i}" for i in range(1, 7)]
D = [f"d{i}" for i in range(7)]
S = [f"s{i}" for i in range(1, 7)]
HEADER = ("seed task arm phase part start cap need".split() + W + D + S
          + ["saturated"] + OUTPUT.split())


def origins():
    keys = list(map(int, np.random.default_rng(2700627).integers(2070000000, 2140000000, N)))
    if len(set(keys)) != N:
        raise ValueError("colliding origins")
    return keys


def cases():
    return [(s, task, arm) for s in origins() for task in NEED for arm in ARMS]


def stages(arm, solo=False):
    names = ["short", "target", "older"] if arm == "grow" and not solo else []
    return ([("source", i) for i in range(1, 25)] +
            [(n, i) for n in names + ["hard"] for i in range(1, 5)])


def build(path, flags=("-O3",)):
    exe = Path(path) / "one"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                    *flags, HERE/"study.cpp", "-o", exe], check=True)
    return exe


def validate(key, rows, solo=False):
    seed, task, arm = key
    need = NEED[task]
    cap = need-1 if arm == "cap" else 6
    expect = stages(arm, solo)
    if len(rows) != len(expect):
        raise ValueError("incomplete trajectory")
    donor = previous = None
    for (phase, part), row in zip(expect, rows):
        if len(row) != len(HEADER) or row[:5] != [str(seed), task, arm, phase, str(part)]:
            raise ValueError("unexpected identity or order")
        v = dict(zip(HEADER[5:], map(int, row[5:])))
        source = phase == "source"
        duration = 2400 if source else 3600
        old = previous if source or part > 1 else donor
        start = old["start"] + old["ticks"] if old else 0
        a, t, b = v["active"], v["ticks"], v["births"]
        if min(v.values()) < 0 or v["start"] != start or v["need"] != need or v["cap"] != cap:
            raise ValueError("invalid design or clock")
        if old is not None and not old["active"] and any(map(int, row[8:])):
            raise ValueError("resurrection")
        if not (a <= 512 and t <= duration and (not a or t == duration)
                and t <= v["decisions"] <= t*512 and v["breeders"] <= b
                and v["good"] + v["bad"] <= v["gathers"] <= v["decisions"]
                and v["risk"] <= v["decisions"] and v["altered"] <= v["decisions"]
                and v["max_birth"] <= cap and v["additions"] <= v["up_attempts"]
                and v["deletions"] <= v["down_attempts"]
                and v["up_attempts"] + v["down_attempts"] <= 2*b
                and (b == 0) == (v["max_birth"] == 0)
                and v["point_changes"] <= 2*b*cap*(cap+9)
                and a <= (old["active"] if old else 256) + b):
            raise ValueError("invalid demography or mutations")
        widths, depths, silent = [[v[name] for name in names] for names in (W, D, S)]
        if not (sum(widths) == sum(depths) == a and sum(silent) == 2*a
                and sum(widths[need-1:]) == v["wide"] and sum(depths[need:]) == v["deep"]
                and sum(silent[need-1:]) == v["silent"] and not sum(silent[cap:])
                and v["deep"] <= v["wide"] and v["oldest"] <= v["largest"] <= cap
                and v["largest"] == max((i for i, n in enumerate(widths, 1) if n), default=0)
                and v["oldest"] == max((i for i, n in enumerate(depths) if n), default=0)
                and v["power"] == sum(i*n for i, n in enumerate(widths, 1))
                and v["silent_power"] == sum(i*n for i, n in enumerate(silent, 1))
                and a + v["power"] <= v["copied"] <= 2*v["power"]
                and v["saturated"] <= v["power"] and not v["masked"]):
            raise ValueError("invalid circuit census")
        audited = arm != "recent" and phase in ("source", "hard")
        if not (v["probes"] <= v["checks"] <= v["decisions"]
                and v["favors"] + v["avoids"] + v["same"] == v["probes"]
                and v["favors"] + v["avoids"] <= v["different"] <= v["probes"]-v["weak"]
                and (not audited or not v["altered"]) and (audited or not v["checks"])
                and (arm != "cap" or (v["weak"] == v["probes"] and not v["different"]))):
            raise ValueError("invalid intervention")
        previous = v
        if source:
            donor = v
    return rows


def one(exe, key, solo=False):
    text = subprocess.check_output([exe], text=True,
                                   input=" ".join(map(str, (*key, int(solo))))+"\n")
    return validate(key, list(csv.reader(text.splitlines())), solo)


def run(path, jobs, keys=None, solo=False):
    start = time.monotonic()
    keys = cases() if keys is None else keys
    with tempfile.TemporaryDirectory() as work, Path(path).open("x", newline="") as out:
        exe = build(work)
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for i, rows in enumerate(pool.map(lambda key: one(exe, key, solo), keys), 1):
                writer.writerows(rows)
                out.flush()
                if i % 9 == 0 or i == len(keys):
                    print(f"{i}/{len(keys)} validated in {time.monotonic()-start:.1f}s",
                          file=sys.stderr, flush=True)


def read(path):
    data = {}
    with Path(path).open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("invalid header")
        for key in cases():
            rows = validate(key, [next(reader, []) for _ in stages(key[-1])])
            data[key] = {(r[3], int(r[4])): dict(zip(HEADER[5:], map(int, r[5:]))) for r in rows}
        if next(reader, None) is not None:
            raise ValueError("trailing data")
    return data


def ratio(a, b):
    return a/b if b else 0.0


def individual(data, seed, task):
    grow, cap, recent = [data[seed, task, arm] for arm in ARMS]
    def live(panel, phase="hard"):
        return int(panel[phase, 4]["active"] > 0)

    def breeders(phase):
        return sum(grow[phase, i]["breeders"] for i in range(1, 5))

    def width(row):
        return ratio(row["power"], row["active"])

    def deep(row):
        return ratio(row["deep"], row["active"])

    g, r = grow["source", 24], recent["source", 24]
    windows = [grow["source", i] for i in range(22, 25)]
    alive = live(grow)
    return dict(
        majority=alive-.5, versus_cap=alive-live(cap), versus_recent=alive-live(recent),
        versus_short=alive-live(grow, "short"), versus_target=alive-live(grow, "target"),
        older_vs_target=live(grow, "older")-live(grow, "target"),
        target_breeders=breeders("hard")-breeders("target"),
        width_vs_silent=width(g)-ratio(g["silent_power"], 2*g["active"]),
        width_vs_recent=width(g)-width(r), depth_vs_recent=deep(g)-deep(r),
        depth_majority=deep(g)-.5,
        choice=ratio(sum(w["favors"]-w["avoids"] for w in windows), sum(w["probes"] for w in windows)),
    )


def effects(data):
    vectors = {}
    for task in NEED:
        rows = [individual(data, s, task) for s in origins()]
        for name in rows[0]:
            vectors[task+"_"+name] = [row[name] for row in rows]
    return summarize(vectors, seed=2700631)


def report(path):
    table = effects(read(path))
    writer = csv.DictWriter(sys.stdout, fieldnames=table[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=range(1, 17))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--one", type=int, choices=range(N), metavar="INDEX")
    cli.add_argument("--task", choices=NEED, default="blocks")
    cli.add_argument("--arm", choices=ARMS, default="grow")
    args = cli.parse_args()
    if args.one is not None:
        run(args.output, 1, [(origins()[args.one], args.task, args.arm)], solo=True)
    else:
        if not args.check:
            run(args.output, args.jobs)
        report(args.output)
