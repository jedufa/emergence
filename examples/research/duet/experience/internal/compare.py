"""Paired tests of one energy observation per tick in standard ternary circuits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from ... import panel
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import panel

N = 96
WIDTHS = (8, 6)
CASES = ((8, 31), (8, 60), (6, 31))
ARMS = ("intact", "cut", "repeat", "after", "blind")
TRAIN = list("123456")
BASE = ("alive births breeders mutations ticks decisions bad_sites gathers risky_attempts "
        "good bad earned lost").split()
PRELIM = ("checked paired visible up down both neither opposed reverse new_up new_down "
          "changed actual_rise actual_fall").split()
MORE = ("triplets ordered inverse changed_cut gain_repeat gain_cut safe risky "
        "repeat_safe repeat_risky cut_safe cut_risky").split()
SIGNED = {"actual_rise", "actual_fall", "gain_repeat", "gain_cut",
          "repeat_safe", "repeat_risky", "cut_safe", "cut_risky"}
HEADER = ["seed", "host", "width", "stage"] + BASE + PRELIM + MORE


def stages(width):
    return TRAIN + ["founders"] + [
        f"{threshold}_{arm}{suffix}" for w, threshold in CASES if w == width
        for arm in ARMS for suffix in ("_start", "")
    ]


ORDER = [(w, stage) for w in WIDTHS for stage in stages(w)]


def seeds(i, development):
    if development:
        return 1050000013 + 2111*i, 1060000019 + 2179*i
    return 1220000033 + 2113*i, 1230000037 + 2143*i


def totals(x, limit, probe=None, matched=True):
    if (any(v < 0 for k, v in x.items() if k not in SIGNED) or
            x["alive"] > 512 or x["breeders"] > x["births"] or
            x["ticks"] > limit or (x["alive"] and x["ticks"] != limit) or
            x["decisions"] > 512*x["ticks"] or 2*x["births"] > x["decisions"] or
            not x["bad"] <= x["risky_attempts"] <= min(x["bad_sites"], x["gathers"]) or
            not x["good"] <= x["gathers"]-x["risky_attempts"] <= x["decisions"]-x["bad_sites"] or
            not x["good"] <= x["earned"] <= 7*x["good"] or
            not x["bad"] <= x["lost"] <= 7*x["bad"] or (limit != 2400 and x["mutations"])):
        raise ValueError("invalid demographic or harvest totals")
    if not probe:
        if any(x[k] for k in PRELIM + (MORE if matched else [])):
            raise ValueError("unexpected measurement")
        return
    n = x["paired"]
    if probe == "founders":
        if (x["alive"] != 256 or x["checked"] or n != 1792 or x["visible"] != n or
                x["triplets"] != n or any(x[k] for k in BASE[1:] + PRELIM[11:] + MORE[3:])):
            raise ValueError("invalid founder probe")
    elif not n <= x["checked"] <= x["decisions"]:
        raise ValueError("invalid sampled decision count")
    if (n != sum(x[k] for k in ("up", "down", "both", "neither")) or
            not x["up"] + x["down"] <= x["visible"] <= n or
            x["new_up"] + x["new_down"] > x["visible"] or
            x["opposed"] > min(x["up"], x["new_up"]) or
            x["reverse"] > min(x["down"], x["new_down"]) or
            not abs(x["actual_rise"]) + abs(x["actual_fall"]) <= x["changed"] <= x["visible"] or
            (probe == "cut" and x["up"] + x["down"] + x["changed"])):
        raise ValueError("invalid replay")
    if not matched:
        return
    if (x["ordered"] > x["opposed"] or x["inverse"] > x["reverse"] or
            not x["ordered"] + x["inverse"] <= x["triplets"] <= x["visible"] or
            x["safe"] + x["risky"] > n or x["changed_cut"] > n or
            (probe == "cut" and x["changed_cut"])):
        raise ValueError("invalid matched histories")
    for mode, changes in (("repeat", x["changed"]), ("cut", x["changed_cut"])):
        safe, risky = abs(x[mode+"_safe"]), abs(x[mode+"_risky"])
        if (safe > x["safe"] or risky > x["risky"] or safe + risky > changes or
                abs(x["gain_"+mode]) > 7*min(changes, x["safe"] + x["risky"])):
            raise ValueError("impossible intake difference")


def validate(key, width, rows):
    if width not in WIDTHS or len(rows) != len(stages(width)):
        raise ValueError("incomplete case")
    previous = None
    for stage, row in zip(stages(width), rows):
        if len(row) != len(HEADER) or row[:4] != list(map(str, (*key, width, stage))):
            raise ValueError("wrong identity or order")
        x = dict(zip(HEADER[4:], map(int, row[4:])))
        limit = (2400 if stage in TRAIN else 0 if stage == "founders" else
                 1800 if stage.endswith("_start") else 5400)
        arm = stage.split("_")[1] if "_" in stage else stage
        totals(x, limit, arm if arm in ("intact", "cut", "founders") else None)
        if limit in (2400, 5400) and previous == 0 and any(x.values()):
            raise ValueError("activity after extinction")
        previous = x["alive"]
    return rows


def produce(path, jobs, header, cpp, tasks, run_case):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "study"
        subprocess.run(panel.FLAGS + [Path(__file__).with_name(cpp), "-o", exe], check=True)
        with path.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            for batch in pool.map(lambda task: run_case(exe, task), tasks):
                writer.writerows(batch)
                f.flush()


def one(exe, task):
    key, width = task
    out = subprocess.check_output([exe], input=f"{key[0]} {key[1]} {width}\n", text=True)
    return validate(key, width, list(csv.reader(out.splitlines())))


def tasks(development):
    return [(seeds(i, development), w) for i in range(4 if development else N) for w in WIDTHS]


def load(path, development=False):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("unexpected schema")
        rows = list(reader)
    offset = 0
    for key, w in tasks(development):
        end = offset + len(stages(w))
        validate(key, w, rows[offset:end])
        offset = end
    if offset != len(rows):
        raise ValueError("extra rows")
    return {arm: {k: np.array([int(r[h]) for r in rows[i::len(ORDER)]])
                  for h,k in enumerate(HEADER) if k != "stage"}
            for i,arm in enumerate(ORDER)}


def effects(data):
    out = {}
    for w, minimum in CASES:
        label = f"w{w}_t{minimum}_"
        own = data[w, f"{minimum}_intact"]
        for mode in ARMS[1:]:
            alt = data[w, f"{minimum}_{mode}"]
            out[label+"breeders_"+mode] = own["breeders"] - alt["breeders"]
        n = np.maximum(1, own["paired"])
        out[label+"previous"] = (own["up"] - own["down"]) / n
        out[label+"joint"] = (own["opposed"] - own["reverse"]) / n
        out[label+"intake_cut"] = own["gain_cut"] / n
        out[label+"intake_repeat"] = own["gain_repeat"] / n
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--development", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    if not args.score_only:
        produce(args.output, args.jobs, HEADER, "compare.cpp", tasks(args.development), one)
    data = load(args.output, args.development)
    if not args.development:
        results = panel.summarize(effects(data), seed=122853, draws=100000)
        writer = csv.DictWriter(sys.stdout, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
