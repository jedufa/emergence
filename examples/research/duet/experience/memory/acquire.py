"""Two initially blank units, one ending energy and a heritable ordering."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import explore
    from ....delay.paired import summarize
else:
    import explore
    sys.path.insert(0,str(Path(__file__).resolve().parents[3] / "delay"))
    from paired import summarize

N=96
ARMS="own cut same drop keep food other blank strict erased ongoing control".split()
TRAIN=list("123456")
STAGES=["initial"]+TRAIN+[a+s for a in ARMS for s in ("_start","")]
STRUCTURE="connected carry opposing motor".split()
EXTRA="matched prefer avoid stable absent coded inexact".split()
HEADER=["seed","host","units","stage",*STRUCTURE,*explore.OBS,*EXTRA]


def seeds(i):
    if i not in range(N):
        raise ValueError("outside acquisition panel")
    return 1280000013+2113*i,1290000019+2143*i,2


def validate(key,rows,stages=STAGES):
    if len(rows)!=len(stages):
        raise ValueError("missing stage")
    prev=None
    for stage,r in zip(stages,rows):
        if len(r)!=len(HEADER) or r[:4]!=list(map(str,(*key,stage))):
            raise ValueError("identity or column mismatch")
        x=dict(zip(HEADER[4:],map(int,r[4:])))
        if min(x.values())<0:
            raise ValueError("negative count")
        if stage=="initial":
            if x["alive"]!=256 or sum(x.values())!=256:
                raise ValueError("unexpected founders")
            prev=x
            continue
        name=stage.split("_")[0]
        warm=stage.endswith("_start")
        train=stage in TRAIN
        audit=name in {"own","cut","strict"}
        limit=2400 if train else 1800 if warm else 5400
        explore.validate_counts(x,limit,train or name in {"ongoing","control"},audit,name=="cut")
        if not x["motor"]<=x["opposing"]<=x["carry"]<=x["connected"]<=x["alive"]:
            raise ValueError("impossible channel census")
        if ((not warm and not prev["alive"] and any(x.values())) or
                (warm and not source and any(x.values()))):
            raise ValueError("resurrection")
        if stage=="6":
            source=x["alive"]
        if (x["matched"]!=sum(x[f] for f in EXTRA[1:5]) or
                not x["inexact"]<=x["coded"]<=x["matched"]<=x["checked"] or
                (name=="cut" and x["prefer"]+x["avoid"]+x["coded"])):
            raise ValueError("invalid matched replay")
        if name in set(TRAIN)|{"own","cut","blank","strict","ongoing"} and x["altered"]:
            raise ValueError("unscheduled replacement")
        if name=="blank" and x["changed"]:
            raise ValueError("activity from zero")
        prev=x
    return rows


def load(path,n=N):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=HEADER:
            raise ValueError("unexpected header")
        rows=list(reader)
    m=len(STAGES)
    if len(rows)!=n*m:
        raise ValueError("incomplete panel")
    for i in range(n):
        validate(seeds(i),rows[i*m:(i+1)*m])
    return {stage:{k:np.array([int(r[h]) for r in rows[i::m]])
                   for h,k in enumerate(HEADER) if k!="stage"}
            for i,stage in enumerate(STAGES)}


def effects(d):
    def alive(k):
        return (d[k]["alive"]>0).astype(int)
    def bred(k):
        return d[k]["breeders"]
    def preference(k):
        return (d[k]["prefer"]-d[k]["avoid"])/np.maximum(1,d[k]["matched"])
    return dict(
        ordinary=alive("own")-.5,
        timing=bred("own")-bred("same"),
        link=bred("own")-bred("cut"),
        direction=preference("own"),
        persistence=bred("other")-bred("food"),
        stricter=alive("strict")-.5,
        access=bred("strict")-bred("erased"),
        maintained=alive("ongoing")-.5,
        continuing=bred("ongoing")-bred("control"),
    )


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    if not args.score_only:
        explore.run(args.output,args.jobs,map(seeds,range(N)),Path(__file__).with_suffix(".cpp"),
                    HEADER,validate)
    results=summarize(effects(load(args.output)),seed=128781,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)


if __name__=="__main__":
    main()
