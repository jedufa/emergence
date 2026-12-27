"""Independent long-duration test with a gentler first 4,800 ticks."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import acquire as a
else:
    import acquire as a

N=96
NAMES=["constant","gentle","matched"]
TRANSFER=["own_start","own","same_start","same"]
STAGES=list(map(str,range(1,25)))+TRANSFER
HEADER=[*a.HEADER[:3],"schedule",*a.HEADER[3:]]


def cases():
    seeds=np.random.default_rng(150331).integers(1500000000,1700000000,(N,2))
    if len(set(seeds.ravel()))!=2*N:
        raise ValueError("colliding keys")
    return [(int(s),int(h),2,k) for s,h in seeds for k in range(3)]


def validate(key,rows):
    if len(rows)!=len(STAGES):
        raise ValueError("incomplete case")
    prev=None
    for stage,r in zip(STAGES,rows):
        if len(r)!=len(HEADER) or r[:5]!=list(map(str,(*key,stage))):
            raise ValueError("identity error")
        x=dict(zip(HEADER[5:],map(int,r[5:])))
        train=stage not in TRANSFER
        warm=stage.endswith("_start")
        if min(x.values())<0:
            raise ValueError("negative count")
        a.explore.validate_counts(x,2400 if train else 1800 if warm else 5400,True,False)
        if not x["motor"]<=x["opposing"]<=x["carry"]<=x["connected"]<=x["alive"]:
            raise ValueError("channel census error")
        if any(x[k] for k in a.EXTRA) or (x["altered"] and not stage.startswith("same")):
            raise ValueError("unexpected intervention")
        past=source if warm else prev
        if past is not None and not past["alive"] and any(x.values()):
            raise ValueError("activity after extinction")
        if stage=="24":
            source=x
        prev=x
    return rows


def load(path):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=HEADER:
            raise ValueError("invalid header")
        rows=list(reader)
    m=len(STAGES)
    if len(rows)!=3*N*m:
        raise ValueError("unexpected row count")
    for j,key in enumerate(cases()):
        validate(key,rows[j*m:(j+1)*m])
    return {(name,stage):{k:np.array([int(r[h]) for r in rows[j*m+i::3*m]])
                          for h,k in enumerate(HEADER) if k!="stage"}
            for j,name in enumerate(NAMES) for i,stage in enumerate(STAGES)}


def effects(d):
    def live(name,t="own"):
        return (d[name,t]["alive"]>0).astype(int)
    out={}
    for name in NAMES:
        out[name+"_majority"]=live(name)-.5
        out[name+"_survival"]=live(name)-live(name,"same")
        out[name+"_timing"]=d[name,"own"]["breeders"]-d[name,"same"]["breeders"]
    for ref in ("constant","matched"):
        out["early_over_"+ref]=live("gentle","6")-live(ref,"6")
        out["donor_over_"+ref]=live("gentle","24")-live(ref,"24")
        out["challenge_over_"+ref]=live("gentle")-live(ref)
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--score-only",action="store_true")
    cli.add_argument("--jobs",type=int,default=3)
    args=cli.parse_args()
    if not args.score_only:
        a.explore.run(args.output,args.jobs,cases(),Path(__file__).with_suffix(".cpp"),HEADER,validate)
    table=a.summarize(effects(load(args.output)),seed=150332,draws=20000)
    writer=csv.DictWriter(sys.stdout,list(table[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
