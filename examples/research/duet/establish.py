"""Independent test of an additional interval during the longer forecast task."""
import argparse
import csv
from pathlib import Path
import numpy as np
import sys
if __package__:
    from . import bridge, panel
else:
    import bridge, panel

N = 96
CURVES = (0,1,2,3)
ORDER = bridge.layout(CURVES,True)


def seeds(i):
    return 930000023+2053*i,940000027+2069*i,1-2*(i%2),1-2*((i//2)%2)


def load(path):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader)!=bridge.HEADER:
            raise ValueError("unexpected header")
        rows = list(reader)
    m = len(ORDER)
    if len(rows) != N*m:
        raise ValueError("incomplete establishment panel")
    for i in range(N):
        bridge.validate(seeds(i),rows[i*m:(i+1)*m],CURVES,extended=True)
    return {key: {k:np.array([int(r[h]) for r in rows[i::m]])
                  for h,k in enumerate(bridge.HEADER) if k!="stage"}
            for i,key in enumerate(ORDER)}


def effects(data):
    def success(i):
        return (data[i,"intact"]["alive"]>0).astype(int)
    def bred(arm):
        return data[3,arm]["breeders"]
    return dict(
        above_half=success(3)-0.5,
        far_vs_direct=success(3)-success(0),
        far_vs_flat=success(3)-success(1),
        far_vs_reverse=success(3)-success(2),
        timing=bred("intact")-np.maximum.reduce([bred(k) for k in bridge.EXTENDED[1:6]]),
        cues=bred("intact")-np.maximum(bred("noise_a"),bred("noise_b")),
        feedback=bred("intact")-bred("cut"),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    if not args.score_only:
        bridge.run(args.output,args.jobs,[seeds(i) for i in range(N)],CURVES,extended=True)
    results=panel.summarize(effects(load(args.output)),seed=93287,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
