"""Can a population persist when a newborn must obtain energy to breed?"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import screen, confirm, transport
else:
    import screen, confirm, transport

N=96
LAWS=("full","asym","static")
EXTRA="blind inverted random immediate iid ongoing ongoing_blind".split()
LEVELS="128 224 288 320 352 384".split()


def labels():
    for law in LAWS:
        for stage in LEVELS:
            yield f"{law}_{stage}"
        for k in ["own"]+(EXTRA if law=="full" else []):
            yield f"{law}_{k}_start"
            yield f"{law}_{k}"


STAGES=list(labels())


def seeds(i):
    return 1140000019+2113*i,1150000033+2143*i,8,8


def validate(key,rows,stages=STAGES):
    transport.validate(key,rows,stages)
    for i,k in enumerate(stages):
        if k.endswith("_start") and rows[i][5]=="0" and any(map(int,rows[i+1][5:])):
            raise ValueError("activity after extinction")
        if k.split("_",1)[1] in LEVELS[1:] and rows[i-1][5]=="0" and any(map(int,rows[i][5:])):
            raise ValueError("source restarted")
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
        return d["full_"+k]["breeders"]
    return dict(
        majority=alive("full_own")-0.5,
        ongoing=alive("full_ongoing")-0.5,
        symmetric=alive("full_own")-alive("asym_own"),
        transport=alive("full_own")-alive("static_own"),
        feedback=bred("own")-np.maximum.reduce([bred(k) for k in ("blind","inverted","random")]),
        continuing_feedback=bred("ongoing")-bred("ongoing_blind"),
        older=bred("own")-bred("immediate"),
        persistence=alive("full_own")-alive("full_iid"),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    if not args.score_only:
        run(args.output,args.jobs,[seeds(i) for i in range(N)])
    results=confirm.panel.summarize(effects(load(args.output)),seed=114923,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
