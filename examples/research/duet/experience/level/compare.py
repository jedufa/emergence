"""Prospective paired comparison of post-transition energy readings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from . import measure
    from ... import panel
else:
    import measure
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import panel

N = 96
MODELS = ("centered", "raw")
TEST = "own blind immediate delayed repeat iid".split()
STAGES = measure.TRAIN + ["probe"] + TEST
ORDER = [(m, k) for m in MODELS for k in STAGES]
PAIRS = "checked paired visible up down both neither".split()
HEADER = ["seed", "host", "reading", "stage"] + measure.screen.HEADER[5:24] + PAIRS


def seeds(i):
    return 1110000023+2113*i, 1120000009+2143*i


def keys(dev):
    return [k[:2] for k in measure.KEYS] if dev else [seeds(i) for i in range(N)]


def validate(key, model, rows):
    if model not in MODELS or len(rows) != len(STAGES):
        raise ValueError("incomplete case")
    by = {}
    for r, k in zip(rows, STAGES):
        if len(r) != len(HEADER) or r[:4] != list(map(str, (*key, model, k))):
            raise ValueError("unexpected identity")
        x = dict(zip(HEADER[4:], map(int, r[4:])))
        by[k] = r[4:23]
        if (min(x.values()) < 0 or x["alive"] > 512 or x["breeders"] > x["births"]
                or x["paired"] != sum(x[s] for s in ("up", "down", "both", "neither"))
                or not x["up"]+x["down"] <= x["visible"] <= x["paired"]
                or (model == "raw" and x["visible"] != x["paired"])):
            raise ValueError("invalid totals")
        if k == "probe":
            if (x["alive"] != 256 or any(map(int, r[5:24])) or
                    x["paired"] != 1792 or x["visible"] != 1792):
                raise ValueError("invalid founder probe")
            continue
        limit = 2400 if k in measure.TRAIN else 3600
        if (x["ticks"] > limit or (x["alive"] and x["ticks"] != limit)
                or x["decisions"] > 512*x["ticks"] or 2*x["births"] > x["decisions"]
                or (k in TEST and x["mutations"])):
            raise ValueError("invalid observation window")
        if k in ("own", "immediate"):
            if not x["paired"] <= x["checked"] <= x["decisions"] or (
                    k == "immediate" and x["up"]+x["down"]):
                raise ValueError("invalid live probe")
        elif any(x[s] for s in PAIRS):
            raise ValueError("unexpected live probe")
    # Reuse the original check on per-decision exposure and intake.
    labels = measure.TRAIN + TEST
    measure.screen.validate((*key, 8, 8), [
        [*map(str, key), "8", "8", k] + by[k] + ["0"]*16 for k in labels], labels)
    if by["384"][0] == "0" and any(by[k] != by["own"] for k in TEST[:-1]):
        raise ValueError("unexpected blank-host effect")
    return rows


def run(output, jobs, dev=False):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "compare"
        subprocess.run(measure.screen.FLAGS + [Path(__file__).with_suffix(".cpp"), "-o", exe], check=True)

        def one(task):
            key, m = task
            text = subprocess.check_output([exe], text=True,
                                           input=f"{key[0]} {key[1]} {MODELS.index(m)}\n")
            return validate(key, m, list(csv.reader(text.splitlines())))

        tasks = [(key, m) for key in keys(dev) for m in MODELS]
        with output.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for block in pool.map(one, tasks):
                writer.writerows(block)
                f.flush()


def load(path, dev=False):
    with path.open() as f:
        read = csv.reader(f)
        if next(read) != HEADER:
            raise ValueError("unexpected header")
        rows = list(read)
    if len(rows) != len(ORDER)*len(keys(dev)):
        raise ValueError("incomplete panel")
    offset = 0
    for key in keys(dev):
        for m in MODELS:
            validate(key, m, rows[offset:offset+len(STAGES)])
            offset += len(STAGES)
    return {arm: {k: np.array([int(r[h]) for r in rows[i::len(ORDER)]])
                  for h,k in enumerate(HEADER) if k not in ("reading", "stage")}
            for i,arm in enumerate(ORDER)}


def effects(data):
    out = {}
    for m in MODELS:
        own = data[m, "own"]
        for k in ("blind", "iid"):
            out[m+"_survival_"+k] = (own["alive"] > 0).astype(int) - (data[m, k]["alive"] > 0)
        for k in ("blind", "immediate", "repeat", "delayed"):
            out[m+"_breeders_"+k] = own["breeders"] - data[m, k]["breeders"]
        out[m+"_response"] = (own["up"] - own["down"]) / np.maximum(1, own["paired"])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--development", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    if not args.score_only:
        run(args.output, args.jobs, args.development)
    d = load(args.output, args.development)
    if not args.development:
        results = panel.summarize(effects(d), seed=111037, draws=20000)
        w = csv.DictWriter(sys.stdout, list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
