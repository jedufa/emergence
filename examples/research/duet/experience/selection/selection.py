"""Does exact short memory accumulate faster than silent copies on the same pedigree?"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from ..memory import acquire as a
else:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"memory"))
    import acquire as a

CENSUS="path motor gather loop".split()
COPIES=["active","s0","s1","s2","s3"]
HEADER=["seed","host","units","period","time","stage",
        *(m+"_"+k for m in COPIES for k in CENSUS),*a.explore.OBS,*a.EXTRA]
N=96
PERIODS=[8,1]


def stages():
    for k in range(1,13):
        yield k,"train"
        if k not in (6,12):
            continue
        for arm in ["own","same","ongoing","control"]+(["silent"] if k==12 else []):
            yield k,arm+"_start"
            yield k,arm


STAGES=list(stages())


def cases(total=N):
    for i in range(total):
        for period in PERIODS:
            yield 1380000173+2357*i,1390000187+2351*i,2,period


def validate(key,rows):
    if len(rows)!=len(STAGES):
        raise ValueError("incomplete case")
    donor=prev=None
    for (time,stage),r in zip(STAGES,rows):
        if len(r)!=len(HEADER) or r[:6]!=list(map(str,(*key,time,stage))):
            raise ValueError("invalid identity")
        x=dict(zip(HEADER[6:],map(int,r[6:])))
        train=stage=="train"
        name=stage.split("_")[0]
        audit=name in {"own","silent"}
        warm=stage.endswith("_start")
        if min(x.values())<0:
            raise ValueError("negative counter")
        a.explore.validate_counts(x,2400 if train else 1800 if warm else 5400,
                                  train or name in {"ongoing","control"},audit)
        for token in COPIES:
            path,motor,gather,loop=(x[token+"_"+k] for k in CENSUS)
            if (not gather<=motor<=path<=x["alive"] or loop>x["alive"] or
                    (not train and token!="active" and path+loop)):
                raise ValueError("impossible census")
        if (x["matched"]!=sum(x[f] for f in a.EXTRA[1:5]) or
                not x["inexact"]<=x["coded"]<=2*x["matched"] or x["matched"]>x["checked"] or
                (name not in {"same","control"} and x["altered"])):
            raise ValueError("invalid matched replay")
        previous=donor if train or warm else prev
        if previous is not None and not previous["alive"] and any(x.values()):
            raise ValueError("resurrection")
        prev=x
        if train:
            donor=x
    return rows


def load(path,total=N):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=HEADER:
            raise ValueError("bad header")
        rows=list(reader)
    m=len(STAGES)
    if len(rows)!=total*m*len(PERIODS):
        raise ValueError("unexpected row count")
    for j,key in enumerate(cases(total)):
        validate(key,rows[j*m:(j+1)*m])
    data={}
    for j in range(len(PERIODS)*m):
        key=tuple(int(x) for x in rows[j][3:5])+(rows[j][5],)
        data[key]={k:np.array([int(r[h]) for r in rows[j::2*m]])
                   for h,k in enumerate(HEADER) if k!="stage"}
    return data


def enrichment(x,field):
    mean=sum(x[m+"_"+field] for m in COPIES[1:])/4
    return (x["active_"+field]-mean)/np.maximum(1,x["alive"])


def effects(data):
    def alive(length,k,arm):
        return (data[length,k,arm]["alive"]>0).astype(int)
    def bred(arm):
        return data[8,12,arm]["breeders"]
    result={}
    for k in (6,12):
        for name in ("path","gather"):
            a8=enrichment(data[8,k,"train"],name)
            a1=enrichment(data[1,k,"train"],name)
            result[f"{k}_{name}_persistent"]=a8
            result[f"{k}_{name}_independent"]=a1
            result[f"{k}_{name}_contrast"]=a8-a1
        for arm in ("own","ongoing"):
            result[f"{k}_{arm}_contrast"]=alive(8,k,arm)-alive(1,k,arm)
    for arm,ctrl in (("own","same"),("ongoing","control")):
        result[arm+"_time"]=alive(8,12,arm)-alive(8,6,arm)
        result[arm+"_majority"]=alive(8,12,arm)-.5
        result[arm+"_timing"]=bred(arm)-bred(ctrl)
    x=data[8,12,"own"]
    result["direction"]=(x["prefer"]-x["avoid"])/np.maximum(1,x["matched"])
    result["silent"]=bred("own")-bred("silent")
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--score-only",action="store_true")
    cli.add_argument("--jobs",type=int,default=3)
    args=cli.parse_args()
    if not args.score_only:
        a.explore.run(args.output,args.jobs,cases(),Path(__file__).with_suffix(".cpp"),HEADER,validate)
    table=a.summarize(effects(load(args.output)),seed=138118,draws=20000)
    writer=csv.DictWriter(sys.stdout,list(table[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
