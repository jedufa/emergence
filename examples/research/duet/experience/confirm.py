"""Prospective test of feedback from the sign of energy change."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import screen
    from .. import panel
else:
    import screen
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import panel

N=96
HEADER=screen.HEADER+["checked","paired","up","down","both","neither"]
STAGES=("128 224 288 320 352 384 probe own blind inverted unrelated delayed immediate "
        "only_food no_food iid short short_blind long long_blind ordinary ongoing ongoing_blind half").split()


def seeds(i):
    return 1070000009+2113*i,1080000021+2143*i,8,8


def validate(key,rows,stages=STAGES):
    if any(len(r)!=len(HEADER) for r in rows):
        raise ValueError("unexpected columns")
    screen.validate(key,[r[:-6] for r in rows],stages)
    for row,k in zip(rows,stages):
        x=dict(zip(HEADER[5:],map(int,row[5:])))
        if k not in STAGES[:6]+["ongoing","ongoing_blind"] and x["mutations"]:
            raise ValueError("unexpected mutations")
        if k=="own":
            if (not 0<=x["paired"]<=x["checked"]<=x["decisions"] or
                min(map(int,row[-4:]))<0 or sum(map(int,row[-4:]))!=x["paired"]):
                raise ValueError("invalid matched sample")
        elif any(map(int,row[-6:])):
            raise ValueError("misplaced audit")
        if k!="probe":
            limit=2400 if k in STAGES[:6] else 3600
            if (x["ticks"]>limit or (x["alive"] and x["ticks"]!=limit) or
                x["decisions"]>512*x["ticks"] or 2*x["births"]>x["decisions"]):
                raise ValueError("invalid observation window")
    return rows


def run(output,jobs,keys):
    screen.run(output,jobs,keys,Path(__file__).with_suffix(".cpp"),STAGES,HEADER,validate)


def load(path):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader)!=HEADER:
            raise ValueError("unexpected header")
        rows=list(reader)
    m=len(STAGES)
    if len(rows)!=N*m:
        raise ValueError("incomplete panel")
    for i in range(N):
        validate(seeds(i),rows[i*m:(i+1)*m])
    return {key:{k:np.array([int(r[h]) for r in rows[i::m]]) for h,k in enumerate(HEADER) if k!="stage"}
            for i,key in enumerate(STAGES)}


def effects(d):
    def alive(k):
        return (d[k]["alive"]>0).astype(int)
    def bred(k):
        return d[k]["breeders"]
    v=d["own"]
    return dict(
        majority=alive("own")-0.5,
        versus_blind=alive("own")-alive("blind"),
        signed_feedback=bred("own")-np.maximum(bred("inverted"),bred("unrelated")),
        response=(v["up"]-v["down"])/np.maximum(1,v["paired"]),
        nonempty=bred("own")-bred("no_food"),
        longer_memory=bred("own")-bred("immediate"),
        delay=bred("own")-bred("delayed"),
        persistence=alive("own")-alive("iid"),
        shorter=bred("short")-bred("short_blind"),
        longer=bred("long")-bred("long_blind"),
        ongoing=bred("ongoing")-bred("ongoing_blind"),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    if not args.score_only:
        run(args.output,args.jobs,[seeds(i) for i in range(N)])
    results=panel.summarize(effects(load(args.output)),seed=107637,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
