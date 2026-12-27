"""Descriptive contest summaries. The prespecified contrasts are in spread.py."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import spread
else:
    import spread


PAIRS = {"rare": "marker", "single": "single_marker", "equal": "equal_marker",
         "reverse": "resident", "linked": "cut"}


def describe(d):
    for period in spread.LENGTHS:
        for arm, control in PAIRS.items():
            entry = d[period,arm,0]
            start = spread.frequency(entry)
            for k in spread.p.MIX:
                if not np.array_equal(entry[k], d[8,arm,0][k]):
                    raise ValueError("founders changed with risk duration")
            detected = np.zeros_like(start, dtype=bool)
            groups = {"all": np.ones_like(detected)}
            if arm in ("rare", "single", "linked"):
                groups.update(zero=entry["exact"]==0, present=entry["exact"]>0)
            for t in spread.TIMES:
                x, ref = d[period,arm,t], d[period,control,t]
                if (arm != "reverse" and
                        np.any(x["exact"] != x["hom_exact"] + x["het_exact"])):
                    raise ValueError("comparison in a blank or severed pair")
                if arm == "reverse" and x["hom_exact"].any():
                    raise ValueError("comparison in a pair of blank copies")
                detected |= x["exact"]>0
                f, base = spread.frequency(x), spread.frequency(ref)
                live, ref_live = x["alive"]>0, ref["alive"]>0
                for label, use in groups.items():
                    n = use.sum()
                    if not n:
                        continue
                    joint = live & ref_live & use
                    def count(condition):
                        return (use & condition).sum()
                    def average(values, mask=use):
                        return values[mask].mean() if mask.any() else ""
                    yield dict(period=period, arm=arm, control=control, t=t, entry=label, n=n,
                               alive=count(live), retained=count(x["marked"]>0),
                               fixed=count(live & (x["marked"]==2*x["alive"])),
                               mean_freq=average(f), median_freq=np.median(f[use]),
                               mean_copies=average(x["marked"]), above_start=count(f>start),
                               majority=count(f>.5),
                               fell_at_one_rose_here=count((spread.frequency(d[1,arm,t])<start) & (f>start)),
                               above_control=count(f>base), path=count(x["exact"]>0),
                               detected=count(detected), never_seen_up=count((f>start) & ~detected),
                               exact_individuals=x["exact"][use].sum(), carriers=x["carriers"][use].sum(),
                               one_mark=(x["carriers"]-x["two"])[use].sum(), two_marks=x["two"][use].sum(),
                               het_exact=x["het_exact"][use].sum(), hom_exact=x["hom_exact"][use].sum(),
                               control_alive=count(ref_live), control_retained=count(ref["marked"]>0),
                               control_fixed=count(ref_live & (ref["marked"]==2*ref["alive"])),
                               control_freq=average(base), control_copies=average(ref["marked"]),
                               joint=joint.sum(), joint_freq=average(f,joint),
                               joint_control=average(base,joint), joint_delta=average(f-base,joint),
                               joint_copy_delta=average(x["marked"]-ref["marked"],joint))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("--acquire", type=Path, required=True)
    args = p.parse_args()
    rows = list(describe(spread.load(args.panel, spread.d.previous(args.acquire))))
    writer = csv.DictWriter(sys.stdout,list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
