"""Analyze paired worlds, counting extinct populations as zero frequency."""
import argparse
from collections import defaultdict
import csv
from itertools import islice
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import run
    from ..paired import summarize
else:
    import run
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paired import summarize


def load(path, seeds=run.SEEDS):
    groups = defaultdict(list)
    size = 2 * len(run.DOSES) * len(run.ARMS) * len(run.TIMES)
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader, None) != run.HEADER:
            raise ValueError("unexpected panel header")
        for seed in seeds:
            for row in run.validate(seed, list(islice(reader, size))):
                key = (int(row[1]), int(row[3]), row[4], int(row[5]))
                groups[key].append(tuple(map(int, row[6:])))
        if next(reader, None) is not None:
            raise ValueError("trailing rows")
    return {key: dict(zip(run.HEADER[6:], np.array(values).T)) for key, values in groups.items()}


def frequency(r):
    return r["copies"] / (2 * np.maximum(1, r["alive"]))


def contrasts(groups):
    def share(arm, dose):
        return frequency(groups[256, dose, arm, 1800])

    def survival(arm, dose):
        return (groups[1024, dose, arm, 1800]["alive"] > 0).astype(int)

    effects = {}
    for control in ("tag", "noise", "recent", "first", "second"):
        effects["frequency_32_vs_" + control] = share("minimal", 32) - share(control, 32)
    for dose in (1, 2):
        effects[f"frequency_{dose}_vs_tag"] = share("minimal", dose) - share("tag", dose)
    for dose in (32, 512):
        effects[f"survival_{dose}_vs_tag"] = survival("minimal", dose) - survival("tag", dose)
    return effects


def describe(groups):
    for (risk, dose, arm, tick), g in groups.items():
        f = frequency(g)
        tag = groups[risk, dose, "tag", tick]
        both = (g["alive"] > 0) & (tag["alive"] > 0)
        diff = f - frequency(tag)
        # Within-world transmission and ecological rescue are different.
        # Both contributions use the full origin denominator.
        yield dict(strength=risk, dose=dose, arm=arm, tick=tick, n=len(f),
                   survive=int(sum(g["alive"] > 0)), retain=int(sum(f > 0)),
                   majority=int(sum(f > .5)), fixed=int(sum(f == 1)),
                   higher_than_initial=int(sum(f > dose / 512)),
                   mean_copies=g["copies"].mean(), mean_share=f.mean(),
                   mean_alive=g["alive"].mean(), mean_breeders=g["breeders"].mean(),
                   parent_credits=g["direct"].mean() / ((dose + 1) // 2),
                   mean_net=(g["earned"] - g["lost"]).mean(),
                   spoiled=g["bad"].sum() / max(1, (g["bad"] + g["good"]).sum()),
                   both_survive=int(sum(both)), both_contribution=(diff * both).mean(),
                   unequal_survival_contribution=(diff * ~both).mean())


def write(path, rows):
    rows = list(rows)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(path, out):
    groups = load(path)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "arms.csv", describe(groups))
    write(out / "contrasts.csv", summarize(contrasts(groups), seed=80117, draws=20000))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    score(args.panel, args.output)
