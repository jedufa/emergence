"""Run and verify matched source and host trajectories for the founding study."""
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from .. import screen
    from .compiler import build
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import screen
    from compiler import build

@dataclass(frozen=True)
class Pathway:
    threshold: int
    cutoff: int
    low: int = 0
    frozen: int = 0
    slope: int = 32
    mu: int = 8
    risks: tuple = (224,)*6

    def request(self, key):
        fields = (*key, self.threshold, self.cutoff, self.low, self.frozen,
                  self.slope, self.mu, *self.risks)
        return " ".join(map(str, fields))+"\n"


def development(i):
    if i not in range(4):
        raise ValueError("use only the four development keys")
    return 1050000013+2111*i, 1060000019+2179*i


CONFIG = "slope risk threshold cutoff low frozen".split()
METRICS = ("alive384 alive1024 founders founder_first founder_gain direct reached_direct "
           "ready_direct paired_direct first_direct max_direct gap gathers_gap rest_gap "
           "reached ready paired repeat prior gain full exact age least most").split()
STAGES = list("123456") + [a+s for a in ("intact", "last", "drop", "ongoing", "repeat")
                            for s in ("_start", "")]
HEADER = ["path", *CONFIG, *METRICS, *screen.HEADER]


def validate(key, spec, rows):
    if len(rows) != len(STAGES) or any(len(r) != len(HEADER)-1 for r in rows):
        raise ValueError("incomplete trajectory")
    start = len(CONFIG)+len(METRICS)
    screen.validate((*key,8,spec.mu), [r[start:] for r in rows], STAGES)
    for i, (stage, row) in enumerate(zip(STAGES, rows)):
        src = i < 6
        risk = spec.risks[i] if src else 384
        if list(map(int,row[:6])) != [spec.slope, risk, spec.threshold, spec.cutoff, spec.low, spec.frozen]:
            raise ValueError("unexpected treatment")
        x = {k:int(v) for k,v in zip(HEADER[1:], row) if k != "stage"}
        new = i==0 or stage.endswith("_start")
        length = 2400 if src else 1800 if new else 5400
        mutable = not spec.frozen if src else stage.split("_")[0] in ("ongoing","repeat")
        if new:
            previous = 256
        if (min(x[k] for k in METRICS if k!="founder_gain") < 0
                or x["founders"] != (256 if new else 0)
                or x["founder_first"] > x["founders"] or x["alive"] > previous+x["births"]
                or (not previous and (x["ticks"] or x["alive"]))
                or x["ticks"] > length or (x["alive"] and x["ticks"] != length)
                or x["decisions"] > 512*x["ticks"] or not x["ticks"] <= x["decisions"]
                or max(x["alive384"],x["alive1024"]) > 512
                or not mutable and x["mutations"]):
            raise ValueError(f"{key} {stage} invalid timing or demography")
        previous = x["alive"]
        if (x["first_direct"] > x["breeders"] or (not new and x["direct"])
                or not x["first_direct"] <= x["paired_direct"] <= x["ready_direct"]
                <= x["reached_direct"] <= x["direct"] <= x["births"]
                or not x["breeders"] <= x["paired"] <= x["ready"] <= x["reached"] <= x["births"]
                or x["gathers_gap"] + x["rest_gap"] > x["gap"]
                or 2*x["births"] != x["breeders"]+x["repeat"]+x["prior"]+x["founder_first"]):
            raise ValueError(f"{key} {stage} invalid parent counts")
        n = x["breeders"]
        need = spec.threshold - 30 if src else 30
        if (x["full"] > n or x["exact"] > n or (need == 30 and x["full"] != n)
                or n and x["least"] < need or x["gain"] < n*x["least"]
                or x["gain"] > n*x["most"] or not 1*n <= x["age"] <= 511*n
                or not n and (x["least"] or x["most"])):
            raise ValueError(f"{key} {stage} invalid first payment")
        if src and spec.low and x["founder_gain"] < need*x["founder_first"]:
            raise ValueError("endowment-only reproduction")
    return rows


def run(output, keys, paths, jobs):
    with tempfile.TemporaryDirectory(dir=output.resolve().parent) as tmp:
        exe = build(Path(tmp))
        def one(case):
            key, name = case
            spec = paths[name]
            text = subprocess.check_output([exe], input=spec.request(key), text=True)
            rows = validate(key, spec, list(csv.reader(text.splitlines())))
            return [[name]+row for row in rows]

        with ThreadPoolExecutor(jobs) as pool, output.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one, product(keys, paths)):
                writer.writerows(batch)
                f.flush()


def load(path, keys, paths):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("unknown header")
        rows = list(reader)
    m = len(STAGES)
    if len(rows) != len(keys)*len(paths)*m:
        raise ValueError("incomplete cohort")
    for i,(key,name) in enumerate(product(keys, paths)):
        block=rows[i*m:(i+1)*m]
        if any(r[0]!=name for r in block):
            raise ValueError("out-of-order pathway")
        validate(key, paths[name], [r[1:] for r in block])
    return {(name,stage): {k:np.array([int(r[h]) for r in rows[i::len(paths)*m]])
                           for h,k in enumerate(HEADER) if k not in ("path","stage")}
            for i,(name,stage) in enumerate(product(paths, STAGES))}
