"""Test discovery without an increasing risk schedule."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import screen, confirm, transport, earned
else:
    import screen, confirm, transport, earned

N=96
PATHS=("ramp","mild","flat","hard","repeat")
STAGES=[f"{path}_{stage}" for path in PATHS
        for stage in transport.LEVELS+["own_start","own","last_start","last"]]


def seeds(i):
    return 1180000033+2113*i,1190000037+2143*i,8,8


def validate(key,rows,stages=STAGES):
    earned.validate(key,rows,stages)
    for i in range(0,len(rows),10):
        if not int(rows[i+5][5]) and any(rows[i+j][5:]!=rows[i+j+2][5:] for j in (6,7)):
            raise ValueError("different results from blank founders")
    return rows


def run(output,jobs,keys):
    screen.run(output,jobs,keys,Path(__file__).with_suffix(".cpp"),STAGES,screen.HEADER,validate)


def load(path):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader)!=screen.HEADER:
            raise ValueError("unexpected header")
        rows=list(reader)
    m=len(STAGES)
    if len(rows)!=N*m:
        raise ValueError("incomplete panel")
    for i in range(N):
        validate(seeds(i),rows[i*m:(i+1)*m])
    return {key:{k:np.array([int(r[h]) for r in rows[i::m]]) for h,k in enumerate(screen.HEADER) if k!="stage"}
            for i,key in enumerate(STAGES)}


def effects(d):
    def alive(k):
        return (d[k]["alive"]>0).astype(int)
    def bred(k):
        return d[k]["breeders"]
    return dict(
        hard=alive("hard_own")-0.5,
        flat=alive("flat_own")-0.5,
        ramp=alive("ramp_own")-alive("flat_own"),
        abrupt=alive("ramp_own")-alive("hard_own"),
        mild=alive("flat_own")-alive("mild_own"),
        source=alive("flat_384")-alive("repeat_384"),
        inherited=bred("flat_own")-bred("flat_last"),
        training=bred("flat_own")-bred("repeat_own"),
        hard_dependency=bred("hard_own")-bred("hard_last"),
        ramp_dependency=bred("ramp_own")-bred("ramp_last"),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    if not args.score_only:
        run(args.output,args.jobs,[seeds(i) for i in range(N)])
    results=confirm.panel.summarize(effects(load(args.output)),seed=118241,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
