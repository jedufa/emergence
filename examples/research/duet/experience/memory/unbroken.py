"""One unbroken world, full earning required even of the founders."""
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
ARMS="hard repeat mild mild_repeat".split()
STAGES=([f"source{i}" for i in range(1,7)]+[f"early{i}" for i in range(1,5)]
        +[f"source{i}" for i in range(7,25)]+[f"{a}{i}" for a in ARMS for i in range(1,5)])
HEADER=["seed","background",*a.HEADER[2:]]


def cases():
    seeds=np.random.default_rng(170091).integers(1700000000,1900000000,N)
    if len(set(seeds))!=N:
        raise ValueError("colliding origins")
    return [(int(s),144,2) for s in seeds]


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
        a.explore.validate_counts(x,2400 if train else 3600,True,False)
        if not x["motor"]<=x["opposing"]<=x["carry"]<=x["connected"]<=x["alive"]:
            raise ValueError("channel census error")
        if any(x[k] for k in a.EXTRA) or (x["altered"] and "repeat" not in stage):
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
        return (d[name+"4"]["alive"]>0).astype(int)
    def late(name):
        return d[name+"3"]["breeders"]+d[name+"4"]["breeders"]
    hard=live("hard")-live("repeat")
    mild=live("mild")-live("mild_repeat")
    return {
        "hard_majority":live("hard")-.5,
        "hard_timing":hard,
        "hard_early":live("hard")-live("early"),
        "hard_breeders":late("hard")-late("repeat"),
        "mild_timing":mild,
        "mild_breeders":late("mild")-late("mild_repeat"),
        "shock":live("hard")-live("mild"),
        "interaction":hard-mild,
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--score-only",action="store_true")
    cli.add_argument("--jobs",type=int,default=3)
    args=cli.parse_args()
    if not args.score_only:
        a.explore.run(args.output,args.jobs,cases(),Path(__file__).with_suffix(".cpp"),HEADER,validate)
    table=a.summarize(effects(load(args.output)),seed=170092,draws=20000)
    writer=csv.DictWriter(sys.stdout,list(table[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
