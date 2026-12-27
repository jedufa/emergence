"""A matched environmental switch within a continuously evolving world."""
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
ARMS="hold price risk risk_off both both_off step ramp ramp_off".split()
STAGES=[f"source{i}" for i in range(1,13)]+[f"{name}{k}" for name in ARMS for k in range(1,9)]
HEADER=["seed","training",*a.HEADER[2:]]


def cases():
    seeds=np.random.default_rng(140310).integers(1400000000,1500000000,N)
    if len(set(seeds))!=N:
        raise ValueError("colliding origins")
    return [(int(s),28800,2) for s in seeds]


def validate(key,rows):
    if len(rows)!=len(STAGES):
        raise ValueError("incomplete trajectory")
    donor=prev=None
    for stage,r in zip(STAGES,rows):
        if len(r)!=len(HEADER) or r[:4]!=list(map(str,(*key,stage))):
            raise ValueError("bad identity")
        x=dict(zip(HEADER[4:],map(int,r[4:])))
        train=stage.startswith("source")
        if min(x.values())<0:
            raise ValueError("negative counter")
        a.explore.validate_counts(x,2400 if train else 1800,True,False)
        if not x["motor"]<=x["opposing"]<=x["carry"]<=x["connected"]<=x["alive"]:
            raise ValueError("channel census error")
        if any(x[k] for k in a.EXTRA) or (x["altered"] and "_off" not in stage):
            raise ValueError("unscheduled intervention")
        old=donor if train or stage.endswith("1") else prev
        if old is not None and not old["alive"] and any(x.values()):
            raise ValueError("resurrection")
        prev=x
        if train:
            donor=x
    return rows


def load(path):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=HEADER:
            raise ValueError("header mismatch")
        rows=list(reader)
    m=len(STAGES)
    if len(rows)!=N*m:
        raise ValueError("unexpected rows")
    for i,key in enumerate(cases()):
        validate(key,rows[i*m:(i+1)*m])
    return {s:{k:np.array([int(r[h]) for r in rows[i::m]]) for h,k in enumerate(HEADER)
               if k!="stage"} for i,s in enumerate(STAGES)}


def effects(d):
    def live(name):
        return (d[name+"8"]["alive"]>0).astype(int)
    def final_breeders(name):
        return sum(d[name+str(i)]["breeders"] for i in range(5,9))
    out={
        "threshold_low":live("price")-live("hold"),
        "threshold_high":live("both")-live("risk"),
        "hazard_low":live("risk")-live("hold"),
        "hazard_high":live("both")-live("price"),
        "interaction":live("both")-live("price")-live("risk")+live("hold"),
        "gradual":live("ramp")-live("step"),
        "gradual_breeders":final_breeders("ramp")-final_breeders("step"),
    }
    for arm in ("risk","both","ramp"):
        out[arm+"_majority"]=live(arm)-.5
        out[arm+"_survival"]=live(arm)-live(arm+"_off")
        out[arm+"_breeders"]=final_breeders(arm)-final_breeders(arm+"_off")
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--score-only",action="store_true")
    cli.add_argument("--jobs",type=int,default=3)
    args=cli.parse_args()
    if not args.score_only:
        a.explore.run(args.output,args.jobs,cases(),Path(__file__).with_suffix(".cpp"),HEADER,validate)
    table=a.summarize(effects(load(args.output)),seed=140311,draws=20000)
    writer=csv.DictWriter(sys.stdout,list(table[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
