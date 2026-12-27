"""Reproduce the two-sign prospective panel or the separate development run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from ..delay.paired import summarize
    from .pilot import FLAGS
else:
    sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "delay"))
    from paired import summarize
    from pilot import FLAGS

N, DEVELOPMENT = 96, 12
DEN = 256 * 16 * 7
HEADER = ("seed host a b units lag gain mu extent stage "
          "alive births breeders decisions good bad earned lost mutations "
          "gg gb bg bb ggg ggb gbg gbb ctx hit0 hit1 hit2 hit3 joint majority "
          "a1 a2 a3 b1 b2 b3").split()
ORDER = ("warm first early_probe early_a early_both add rise hard late_probe "
         "no_feedback_probe circuit_probe intact noise_a noise_b cut circuit with_policy "
         "with_traits native late_a late_b a_short a_long b_short b_long fourth ordinary "
         "alone_add alone_rise alone_hard alone_probe alone_a alone_both both_warm "
         "both_first both_add both_rise both_hard both_probe both_transfer").split()
DONOR = set("warm first add rise hard alone_add alone_rise alone_hard both_warm "
            "both_first both_add both_rise both_hard".split())


def seeds(i, development=False):
    if development:
        return 822000001 + 2153*i, 832000001 + 1721*i, 1-2*(i % 2), 1-2*((i//2) % 2)
    return 840000041 + 2179*i, 850000067 + 2069*i, 1-2*(i % 2), 1-2*((i//2) % 2)


def validate(i, rows, development=False):
    if len(rows) != len(ORDER):
        raise ValueError("incomplete origin")
    for row, name in zip(rows, ORDER):
        key = (*seeds(i, development), 3, 1, 96, 8, 1, name)
        if len(row) != len(HEADER) or row[:10] != list(map(str, key)):
            raise ValueError("bad identity or order")
        r = dict(zip(HEADER[10:], map(int, row[10:])))
        if min(map(int, row[10:34])) < 0 or r["alive"] > 512 or r["breeders"] > r["births"]:
            raise ValueError("invalid counts")
        if (2*r["births"] > r["decisions"] or not r["good"] <= r["earned"] <= 7*r["good"]
                or not r["bad"] <= r["lost"] <= 7*r["bad"]):
            raise ValueError("bad reproduction or harvest")
        if name not in DONOR and r["mutations"]:
            raise ValueError("recipient mutation")
        cells = ("gg", "gb", "bg", "bb")
        if (sum(r[k] for k in cells) != r["decisions"] or any(r["g"+k] > r[k] for k in cells)
                or r["good"] + r["bad"] > sum(r["g"+k] for k in cells)):
            raise ValueError("decision accounting")
        if name.endswith("_probe"):
            if (r["alive"] != 256 or any(map(int, row[11:27])) or r["ctx"] != DEN
                    or r["majority"] > 256 or any(abs(int(v)) > DEN for v in row[28:])
                    or r["a2"] != r["hit0"] - r["hit2"] or r["b1"] != r["hit0"] - r["hit1"]
                    or r["joint"] > min(r["hit0"], *(DEN-r["hit"+j] for j in "123"))
                    or not 57*r["majority"] <= r["joint"] <= 56*(256+r["majority"])):
                raise ValueError("impossible probe")
            if name == "no_feedback_probe" and any(r[k] for k in ("joint","a2","a3","b2","b3")):
                raise ValueError("delayed response after cut")
        elif any(map(int, row[27:])):
            raise ValueError("probe at wrong time")
    return rows


def run(path, jobs, development=False):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "panel"
        subprocess.run(FLAGS + [Path(__file__).with_name("panel.cpp"), "-o", exe], check=True)

        def one(i):
            data = " ".join(map(str, seeds(i, development))) + " 1 96 8 1\n"
            output = subprocess.check_output([exe], input=data, text=True)
            return validate(i, list(csv.reader(output.splitlines())), development)

        with path.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for rows in pool.map(one, range(DEVELOPMENT if development else N)):
                writer.writerows(rows)
                f.flush()


def load(path, development=False):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("unexpected schema")
        rows = list(reader)
    count = DEVELOPMENT if development else N
    if len(rows) != count * len(ORDER):
        raise ValueError("incomplete panel")
    for i in range(count):
        validate(i, rows[i*len(ORDER):(i+1)*len(ORDER)], development)
    return {name: {k: np.array([int(r[j]) for r in rows[i::len(ORDER)]])
                   for j, k in enumerate(HEADER) if k != "stage"}
            for i, name in enumerate(ORDER)}


def effects(data):
    def bred(arm):
        return data[arm]["breeders"]
    def alive(arm):
        return (data[arm]["alive"] > 0).astype(int)
    early, late, alone = (data[key+"_probe"] for key in ("early","late","alone"))
    return dict(
        first_specificity=(early["a2"]-np.maximum(abs(early["a1"]), abs(early["a3"])))/DEN,
        retained_specificity=(late["a2"]-np.maximum(abs(late["a1"]), abs(late["a3"])))/DEN,
        added_specificity=(late["b1"]-np.maximum(abs(late["b2"]), abs(late["b3"])))/DEN,
        acquired_b=(late["b1"]-early["b1"])/DEN,
        simultaneous=(late["joint"]-np.maximum(early["joint"], alone["joint"]))/DEN,
        both_vs_one=alive("intact")-alive("alone_both"),
        both_vs_early=alive("intact")-alive("early_both"),
        depends_on_a=bred("intact")-bred("noise_a"),
        depends_on_b=bred("intact")-bred("noise_b"),
        timing=bred("intact")-np.maximum.reduce([bred(k) for k in
                                                ("a_short","a_long","b_short","b_long")]),
        full_vs_parts=alive("intact")-np.maximum(alive("circuit"),alive("native")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        run(args.output,args.jobs,args.development)
    data = load(args.output,args.development)
    if args.development:
        print("Development origins only", file=sys.stderr)
        return
    results = summarize(effects(data),seed=84377,draws=20000)
    writer = csv.DictWriter(sys.stdout,list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
