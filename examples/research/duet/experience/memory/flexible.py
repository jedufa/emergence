"""Do loops, input centering or integer coefficients change the outcome?"""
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
MODELS="dense raw integer ordered bias ranked pair2 pair3".split()
CORE="own same strict erased ongoing control".split()
ADDITIONAL="cut recent drop keep food other".split()
STRUCTURE="self loop path simple".split()
HEADER=["seed","host","units","model","stage",*STRUCTURE,*a.explore.OBS,*a.EXTRA]


def stages(k):
    return a.TRAIN+[arm+s for arm in (CORE if k else CORE+ADDITIONAL) for s in ("_start","")]


def cases(total=N):
    for i in range(total):
        for k in range(len(MODELS)):
            yield 1300000081+2333*i,1310000071+2341*i,3 if k==7 else 2,k


def validate(key,rows):
    k=key[3]
    if k not in range(len(MODELS)) or key[2]!=(3 if k==7 else 2) or len(rows)!=len(stages(k)):
        raise ValueError("model or stage mismatch")
    prev=source=None
    for stage,r in zip(stages(k),rows):
        if len(r)!=len(HEADER) or r[:5]!=list(map(str,(*key,stage))):
            raise ValueError("identity or column mismatch")
        x=dict(zip(HEADER[5:],map(int,r[5:])))
        if min(x.values())<0:
            raise ValueError("negative count")
        name=stage.split("_")[0]
        warm=stage.endswith("_start")
        train=stage in a.TRAIN
        audit=k<6 and name in {"own","cut","strict"}
        limit=2400 if train else 1800 if warm else 5400
        a.explore.validate_counts(x,limit,train or name in {"ongoing","control"},audit,name=="cut")
        if (not x["self"]<=x["loop"]<=x["alive"] or
                not x["simple"]<=x["path"]<=x["alive"] or x["simple"]+x["loop"]>x["alive"] or
                (k in (3,5,6,7) and x["loop"]) or (k==4 and x["path"])):
            raise ValueError("impossible channel census")
        if ((not warm and prev is not None and not prev["alive"] and any(x.values())) or
                (warm and not source and any(x.values()))):
            raise ValueError("resurrection")
        if stage=="6":
            source=x["alive"]
        if (x["matched"]!=sum(x[f] for f in a.EXTRA[1:5]) or
                not x["inexact"]<=x["coded"]<=2*x["matched"] or x["matched"]>x["checked"] or
                (name=="cut" and x["prefer"]+x["avoid"]+x["coded"]) or
                (k==4 and x["coded"])):
            raise ValueError("invalid matched replay")
        if (k>=6 and (x["changed"]+x["steady"]+x["simple"]+x["altered"]) or
                name in set(a.TRAIN)|{"own","cut","strict","ongoing"} and x["altered"]):
            raise ValueError("invalid observer field")
        prev=x
    return rows


def load(path,total=N):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=HEADER:
            raise ValueError("unexpected header")
        rows=list(reader)
    d={name:{s:[] for s in stages(k)} for k,name in enumerate(MODELS)}
    pos=0
    for key in cases(total):
        k=key[3]
        end=pos+len(stages(k))
        for r in validate(key,rows[pos:end]):
            d[MODELS[k]][r[4]].append(r)
        pos=end
    if len(rows)!=pos:
        raise ValueError("unexpected surplus")
    return {name:{s:{h:np.array([int(r[j]) for r in block])
                     for j,h in enumerate(HEADER) if h!="stage"} for s,block in model.items()}
            for name,model in d.items()}


def effects(d):
    def alive(m,s="own"):
        return (d[m][s]["alive"]>0).astype(int)
    def bred(m,s):
        return d[m][s]["breeders"]
    def direction(m):
        x=d[m]["own"]
        return (x["prefer"]-x["avoid"])/np.maximum(1,x["matched"])
    f={}
    for m in ("dense","raw","integer","bias"):
        f[m+"_majority"]=alive(m)-.5
        f[m+"_timing"]=bred(m,"own")-bred(m,"same")
        f[m+"_direction"]=direction(m)
    for m in ("raw","integer","ordered","bias","pair2","pair3"):
        f["dense_minus_"+m]=alive("dense")-alive(m)
    f.update(
        rank_replication=alive("ranked")-.5,
        rank_timing=bred("ranked","own")-bred("ranked","same"),
        rank_direction=direction("ranked"),
        rank_control=alive("ranked")-alive("raw"),
        link=bred("dense","own")-bred("dense","cut"),
        older=bred("dense","own")-bred("dense","recent"),
        direct=bred("dense","own")-bred("dense","drop"),
        harvest=bred("dense","other")-bred("dense","food"),
        strict=alive("dense","strict")-.5,
        strict_timing=bred("dense","strict")-bred("dense","erased"),
        ongoing=alive("dense","ongoing")-.5,
        ongoing_timing=bred("dense","ongoing")-bred("dense","control"),
    )
    return f


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    if not args.score_only:
        a.explore.run(args.output,args.jobs,cases(),Path(__file__).with_name("open.cpp"),HEADER,validate)
    results=a.summarize(effects(load(args.output)),seed=130414,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
