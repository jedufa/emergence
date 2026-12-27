"""Random two-action founder policies. Replay one branch or run the 48-origin panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "delay"))
from paired import summarize  # noqa: E402

if __package__:
    from ..growth.pilot import OUTPUT
else:
    sys.path.insert(0, str(HERE.parent / "growth"))
    from pilot import OUTPUT

N = 48
KEYS = [1951000017 + 42131*i for i in range(N)]
ARMS = ("near", "far", "recent")
HEADER = ("seed arm phase part rest_first food_first adjacent first_birth first_descendant "
          "first_wide first_deep generations start hazard " + OUTPUT).split()
PREVIOUS = {"short": ("source", 24), "hard": ("source", 24), "flat": ("source", 24),
            "rise": ("source", 24), "later": ("flat", 6), "blind": ("rise", 6),
            "peak": ("rise", 6)}


def stages(arm, solo=0):
    names = ["source"]
    if arm == "near" and not solo:
        names += ["short", "flat", "later", "rise", "blind", "peak", "hard"]
    elif solo == 2:
        if arm != "near":
            raise ValueError("the gradual trajectory requires near")
        names += ["rise", "peak"]
    else:
        names += ["hard"]
    for phase in names:
        count = 24 if phase == "source" else 6 if phase in ("flat", "rise") else 4
        for part in range(1, count+1):
            yield phase, part


def validate(seed, arm, rows, solo=0):
    order = list(stages(arm, solo))
    if len(rows) != len(order):
        raise ValueError("incomplete trajectory")
    history = {}
    for (phase, part), row in zip(order, rows):
        if len(row) != len(HEADER) or row[:4] != [str(seed), arm, phase, str(part)]:
            raise ValueError("condition or window order mismatch")
        v = dict(zip(HEADER[4:], map(int, row[4:])))
        clocks = v["rest_first"] + v["food_first"]
        if (min(v.values()) < 0 or row[4:7] != rows[0][4:7] or clocks > 256 or
                v["rest_first"] % 2 or v["food_first"] % 2 or 2*v["adjacent"] > clocks or
                (arm != "far" and clocks - 2*v["adjacent"] > 2)):
            raise ValueError("founder schedule mismatch")
        prior = (phase, part-1) if part > 1 else PREVIOUS.get(phase)
        before = history[prior] if prior else None
        start = before["start"]+before["ticks"] if before else 0
        alive = before["active"] if before else 256
        length = 2400 if phase in ("source", "flat", "rise") else 3600
        risk = 144+32*part if phase == "rise" else 144 if length == 2400 else 384
        t, a, b = v["ticks"], v["active"], v["births"]
        if not (v["start"] == start and v["hazard"] == risk and t <= length
                and bool(t) == bool(alive) and (not a or t == length)
                and (alive or not any(v[k] for k in OUTPUT.split()))):
            raise ValueError("clock, risk or extinction mismatch")
        if not (a <= min(alive+b, 512) and t <= v["decisions"] <= 512*t
                and v["risk"] <= v["decisions"] and v["breeders"] <= b
                and v["good"]+v["bad"] <= v["gathers"] <= v["decisions"]
                and v["deep"] <= v["wide"] <= a and a <= v["power"] <= 6*a
                and a+v["power"] <= v["copied"] <= 2*v["power"]
                and v["oldest"] <= v["largest"] <= 6 and v["max_birth"] <= 6
                and bool(v["max_birth"]) == bool(b) and v["silent"] <= 2*a
                and v["additions"] <= v["up_attempts"] and v["deletions"] <= v["down_attempts"]
                and v["up_attempts"]+v["down_attempts"] <= 2*b and v["point_changes"] <= 180*b):
            raise ValueError("invalid demographics or mutation counts")
        for field in HEADER[7:11]:
            old = before[field] if before else 0
            if (old and old != v[field]) or (not old and v[field] and
                                              not (b and start < v[field] <= start+t)):
                raise ValueError("inconsistent first-event clock")
        depth = v["generations"]
        prior_depth = before["generations"] if before else 0
        if not (prior_depth <= depth <= prior_depth+min(t, b)
                and bool(depth) == bool(v["first_birth"]) == bool(prior_depth or b)
                and bool(v["first_descendant"]) == (depth >= 2)
                and (not v["first_descendant"] or v["first_descendant"] > v["first_birth"])
                and (not v["first_wide"] or v["first_wide"] >= v["first_birth"] > 0)
                and (not v["first_deep"] or v["first_deep"] > v["first_wide"] > 0)
                and (prior or bool(v["breeders"]) == (depth >= 2))):
            raise ValueError("invalid ancestry")
        cut = arm == "recent" or phase in ("short", "blind")
        if not (v["probes"] <= v["checks"] <= v["decisions"]
                and v["favors"]+v["avoids"]+v["same"] == v["probes"]
                and v["favors"]+v["avoids"] <= v["different"] <= v["probes"]-v["weak"]
                and v["altered"] <= v["decisions"] and not (v["checks"] if cut else v["altered"])):
            raise ValueError("invalid decision checks")
        history[phase, part] = v
    return history


def build(path):
    exe = Path(path) / "sparse"
    subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                    HERE / "world.cpp", "-o", exe], check=True)
    return exe


def run(path, jobs, keys, solo=0):
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as out:
        exe = build(work)

        def one(key):
            seed, arm = key
            text = subprocess.check_output([exe], input=f"{seed} {arm} {solo}\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            validate(seed, arm, rows, solo)
            return rows

        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for i, rows in enumerate(pool.map(one, keys), 1):
                writer.writerows(rows)
                out.flush()
                if i % 3 == 0 or i == len(keys):
                    print(f"{i}/{len(keys)} validated in {time.monotonic()-start:.1f}s",
                          file=sys.stderr, flush=True)


def records(paths):
    for path in paths:
        with path.open(newline="") as f:
            reader = csv.reader(f)
            if next(reader, None) != HEADER:
                raise ValueError("invalid header")
            yield from reader


def read(paths):
    data = {}
    reader = records(paths)
    for seed in KEYS:
        for arm in ARMS:
            rows = [next(reader, []) for _ in stages(arm)]
            data[seed, arm] = validate(seed, arm, rows)
        near, far, recent = [data[seed, a]["source", 1] for a in ARMS]
        if (any(near[k] != far[k] or near[k] != recent[k] for k in ("rest_first", "food_first"))
                or near["adjacent"] != recent["adjacent"]):
            raise ValueError("unmatched schedules")
    if next(reader, None) is not None:
        raise ValueError("trailing data")
    return data


def individual(near, far, recent):
    def live(arm, phase="hard", part=4):
        return int(arm[phase, part]["active"] > 0)

    def breeders(arm, phase):
        return arm[phase, 4]["breeders"]

    def choice(phase, parts):
        windows = [near[phase, i] for i in parts]
        probes = sum(v["probes"] for v in windows)
        return sum(v["favors"]-v["avoids"] for v in windows)/probes if probes else 0.

    source = live(near, "source", 24)
    hard, peak = live(near), live(near, "peak")
    return dict(
        descendant_near_far=int(near["source", 1]["generations"] > 1)
        - int(far["source", 1]["generations"] > 1),
        source_near_far=source-live(far, "source", 24),
        source_majority=source-.5,
        hard_near_far=hard-live(far),
        hard_near_recent=hard-live(recent),
        hard_short=hard-live(near, "short"),
        breeders_hard_short=breeders(near, "hard")-breeders(near, "short"),
        peak_blind=peak-live(near, "blind"),
        breeders_peak_blind=breeders(near, "peak")-breeders(near, "blind"),
        peak_later=peak-live(near, "later"),
        breeders_peak_later=breeders(near, "peak")-breeders(near, "later"),
        choice_source=choice("source", (22, 23, 24)),
        choice_hard=choice("hard", (4,)),
        choice_peak=choice("peak", (4,)),
        choice_rise_flat=choice("rise", (4, 5, 6))-choice("flat", (4, 5, 6)),
        choice_peak_later=choice("peak", (4,))-choice("later", (4,)),
    )


def effects(data):
    rows = [individual(*(data[seed, a] for a in ARMS)) for seed in KEYS]
    vectors = {name: [row[name] for row in rows] for name in rows[0]}
    return summarize(vectors, seed=19510717, draws=20000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 17))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--one", type=int, choices=range(N), metavar="INDEX")
    group.add_argument("--part", type=int, nargs=2, metavar=("START", "STOP"))
    group.add_argument("--join", type=Path, nargs="+", metavar="CSV")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--gradual", action="store_true")
    args = parser.parse_args()
    if args.one is not None:
        arm = args.arm or "near"
        if args.gradual and arm != "near":
            parser.error("--gradual requires near")
        run(args.output, 1, [(KEYS[args.one], arm)], 2 if args.gradual else 1)
        return
    if args.arm or args.gradual:
        parser.error("--arm and --gradual require --one")
    if args.join:
        read(args.join)
        with args.output.open("x", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(records(args.join))
    elif not args.check:
        start, stop = args.part or (0, N)
        if not 0 <= start < stop <= N:
            parser.error("require 0 <= START < STOP <= 48")
        run(args.output, args.jobs, [(seed, a) for seed in KEYS[start:stop] for a in ARMS])
        if args.part:
            return
    table = effects(read([args.output]))
    writer = csv.DictWriter(sys.stdout, table[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    main()
