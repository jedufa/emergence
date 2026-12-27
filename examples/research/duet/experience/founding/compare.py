"""Prospective test of mating eligibility and foraging under constant exposure."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .run import Pathway, development, run, load
    from .. import confirm
else:
    from run import Pathway, development, run, load
    import confirm

N = 96
PATHS = {
    "standard": Pathway(31, 32),
    "strict": Pathway(60, 32),
    "adjusted": Pathway(60, 64),
    "policy": Pathway(31, 64),
    "strict30": Pathway(60, 32, 1),
    "adjusted30": Pathway(60, 64, 1),
    "mild": Pathway(60, 64, risks=(128,)*6),
    "mild30": Pathway(60, 64, 1, risks=(128,)*6),
}


def seeds(i):
    return 1260000011+2111*i, 1270000031+2179*i


def effects(d):
    def source(name):
        return (d[name, "6"]["alive"] > 0).astype(int)

    def transfer(name, arm="intact"):
        return source(name) * (d[name, arm]["alive"] > 0)

    def ticks(name):
        return sum(d[name, stage]["ticks"] for stage in "123456")

    def first(name):
        x = d[name, "1"]
        return x["first_direct"] / np.maximum(1, x["direct"])

    def gain(arm, *controls):
        def late(test):
            return source("mild30") * d["mild30", test]["breeders"]
        return late(arm) - np.maximum.reduce([late(c) for c in controls])

    return dict(
        original_cost=source("standard")-source("strict"),
        first_payment=first("adjusted")-first("strict"),
        time_gained=ticks("adjusted")-ticks("strict"),
        residual_cost=source("policy")-source("adjusted"),
        moderate=transfer("adjusted")-.5,
        exposure=transfer("mild30")-transfer("adjusted30"),
        frozen=transfer("mild30")-.5,
        earlier=gain("intact", "last", "drop"),
        continuing=transfer("mild30", "ongoing")-.5,
        duplicate=gain("ongoing", "repeat"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--development", action="store_true", help="four old origins, validation only")
    args = p.parse_args()
    keys = [development(i) for i in range(4)] if args.development else [seeds(i) for i in range(N)]
    if not args.score_only:
        run(args.output, keys, PATHS, args.jobs)
    data = load(args.output, keys, PATHS)
    if args.development:
        print("Validated the four development cases.")
    else:
        results = confirm.panel.summarize(effects(data), seed=126771, draws=20000)
        writer = csv.DictWriter(sys.stdout, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
