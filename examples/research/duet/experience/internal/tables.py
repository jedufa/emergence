"""Descriptive counts and origin means for a validated frozen comparison."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import compare
else:
    import compare


def describe(data):
    for w, stage in compare.ORDER:
        row = data[w, stage]
        result = dict(width=w, stage=stage, origins=len(row["seed"]),
                      alive=sum(row["alive"] > 0), positive_breeders=sum(row["breeders"] > 0),
                      mean_alive=row["alive"].mean(), mean_births=row["births"].mean(),
                      mean_breeders=row["breeders"].mean())
        for key in compare.PRELIM + compare.MORE:
            result[key] = row[key].sum()
        for key in ("paired", "ordered", "inverse", "changed", "changed_cut"):
            result["origins_"+key] = sum(row[key] > 0)
        pairs = np.maximum(1, row["paired"])
        for name, pos, neg in (("previous", "up", "down"), ("joint", "opposed", "reverse"),
                               ("order", "ordered", "inverse")):
            result["mean_"+name] = ((row[pos] - row[neg])/pairs).mean()
        for key in ("changed", "changed_cut", "gain_cut", "gain_repeat"):
            result["mean_"+key] = (row[key]/pairs).mean()
        yield result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    summaries = list(describe(compare.load(args.input, args.development)))
    writer = csv.DictWriter(sys.stdout, list(summaries[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summaries)
