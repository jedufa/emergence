"""Exploratory transport and family-budget checks on four earlier level-only starts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import compare, measure
else:
    import compare
    import measure

MODELS = ("centered", "raw", "native")
TEST = ("own", "immediate", "blind", "iid", "ongoing", "ongoing_blind")
STAGES = (*measure.TRAIN, *TEST)
RAMP = ("128", "224", "256", "272", "288")
INTERMEDIATE = ("128", *(s for k in RAMP[1:] for s in (k, *(k+"_"+t for t in TEST[:3]))))
HEADER = compare.HEADER
TASKS = [(i, m) for m in range(3) for i in range(4)]


def validate(i, model, rows, ramp=False):
    stages = INTERMEDIATE if ramp else STAGES
    train = RAMP if ramp else measure.TRAIN
    key = measure.KEYS[i]
    if len(rows) != len(stages):
        raise ValueError("incomplete case")
    by = {}
    for r, stage in zip(rows, stages):
        arm = stage.split("_", 1)[-1] if ramp else stage
        if len(r) != len(HEADER) or r[:4] != list(map(str, (*key[:2], model, stage))):
            raise ValueError("wrong identity")
        x = dict(zip(HEADER[4:], map(int, r[4:])))
        limit = 7200 if arm in TEST else 2400
        if (min(x.values()) < 0 or x["ticks"] > limit or (x["alive"] and x["ticks"] != limit)
                or not 2*x["births"] <= x["decisions"] <= 512*x["ticks"]
                or (arm in TEST[:4] and x["mutations"])):
            raise ValueError("invalid totals or mutation")
        if model != "native" and arm in ("own", "immediate"):
            if (not x["up"]+x["down"] <= x["visible"] <= x["paired"] <= x["checked"] <= x["decisions"]
                    or x["paired"] != sum(x[k] for k in ("up", "down", "both", "neither"))
                    or (model == "raw" and x["visible"] != x["paired"])
                    or (arm == "immediate" and x["up"]+x["down"])):
                raise ValueError("invalid paired decision")
        elif any(x[k] for k in compare.PAIRS):
            raise ValueError("unexpected probe")
        by[stage] = r[4:23]
    measure.screen.validate(key, [[*map(str, key), stage] + by[stage] + ["0"]*16
                                  for stage in stages], stages)
    for a, b in zip(train, train[1:]):
        if int(by[a][0]) == 0 and any(map(int, by[b])):
            raise ValueError("resumed extinct source")
    for k in (RAMP[1:] if ramp else ["384"]):
        prefix = k+"_" if ramp else ""
        if by[k][0] == "0" and any(by[prefix+t] != by[prefix+"own"] for t in TEST[1:3]):
            raise ValueError("unexpected blank-host effect")
    return rows


def run(output, jobs, ramp):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "strict"
        subprocess.run(measure.screen.FLAGS + [Path(__file__).with_suffix(".cpp"), "-o", exe], check=True)

        def one(task):
            i, m = task
            text = subprocess.check_output([exe] + (["--ramp"] if ramp else []), input=f"{i} {m}\n", text=True)
            return validate(i, MODELS[m], list(csv.reader(text.splitlines())), ramp)

        with output.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(HEADER)
            for block in pool.map(one, TASKS):
                w.writerows(block)
                f.flush()


def summary(path, ramp):
    stages = INTERMEDIATE if ramp else STAGES
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("unexpected header")
        data = {}
        for i, m in TASKS:
            rows = validate(i, MODELS[m], [next(reader, []) for _ in stages], ramp)
            for r in rows:
                data[i, m, r[3]] = dict(zip(HEADER[4:], map(int, r[4:])))
        if next(reader, None) is not None:
            raise ValueError("trailing records")
    print("reading,stage,surviving,alive_0,alive_1,alive_2,alive_3,mean_breeders")
    for m, model in enumerate(MODELS):
        for k in stages:
            rows = [data[i, m, k] for i in range(4)]
            counts = [x["alive"] for x in rows]
            print(model, k, sum(v > 0 for v in counts), *counts,
                  sum(x["breeders"] for x in rows)/4, sep=",")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--ramp", action="store_true")
    p.add_argument("--jobs", type=int, default=2, choices=(1, 2))
    args = p.parse_args()
    if not args.score_only:
        run(args.output, args.jobs, args.ramp)
    summary(args.output, args.ramp)
