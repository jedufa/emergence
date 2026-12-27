"""Prospective test of selection pressure on the more distant forecast."""
import argparse
from pathlib import Path
import csv
import sys
import numpy as np
if __package__:
    from . import depth, panel
else:
    import depth, panel

N = 96
PROFILES = {"far":3, "equal":0, "near":5}
ORDER = depth.STAGES+depth.EXTRA


def cases():
    for i in range(N):
        for profile in PROFILES.values():
            yield (890000021+2141*i,900000011+2017*i,1-2*(i%2),1-2*((i//2)%2),4,2,profile,1)


def load(path):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader)!=depth.HEADER:
            raise ValueError("unexpected header")
        rows = list(reader)
    m = len(ORDER)
    if len(rows) != N*len(PROFILES)*m:
        raise ValueError("wrong number of rows")
    for j,case in enumerate(cases()):
        depth.validate(case,rows[m*j:m*(j+1)])
    return {(name,stage): {k:np.array([int(r[h]) for r in rows[m*u+i::m*len(PROFILES)]])
                           for h,k in enumerate(depth.HEADER) if k!="stage"}
            for u,name in enumerate(PROFILES) for i,stage in enumerate(ORDER)}


def effects(data):
    def success(path):
        return (data[path,"intact"]["alive"]>0).astype(int)
    def bred(stage):
        return data["far",stage]["breeders"]
    v = data["far","probe"]
    return dict(
        far_vs_near=success("far")-success("near"),
        far_vs_equal=success("far")-success("equal"),
        a_specific=(v["a2"]-np.maximum(abs(v["a1"]),abs(v["a3"])))/panel.DEN,
        b_specific=(v["b3"]-np.maximum(abs(v["b1"]),abs(v["b2"])))/panel.DEN,
        timing=bred("intact")-np.maximum.reduce([bred(k) for k in depth.EXTRA[1:]]),
        cues=bred("intact")-np.maximum(bred("noise_a"),bred("noise_b")),
        feedback=bred("intact")-bred("cut"),
    )


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--jobs",type=int,default=4)
    args = p.parse_args()
    if not args.score_only:
        depth.run(args.output,args.jobs,cases())
    results = panel.summarize(effects(load(args.output)),seed=89911,draws=20000)
    w = csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
