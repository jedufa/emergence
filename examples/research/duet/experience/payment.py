"""Replay paired-reading transfers with higher eligibility and a longer horizon."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import screen, confirm, transport, pair
else:
    import screen, confirm, transport, pair

N=pair.N
ARMS="reference intact last drop ongoing repeat".split()
MUTATING={"reference","ongoing","repeat"}
STAGES=transport.LEVELS+[name+suffix for name in ARMS for suffix in
                          (["_start","","_long"] if name in MUTATING else ["_start",""])]


def validate(key,rows,stages=STAGES):
    screen.validate(key,rows,stages)
    for i,k in enumerate(stages):
        name=k.split("_")[0]
        x=dict(zip(screen.HEADER[5:],map(int,rows[i][5:])))
        limit=2400 if name in transport.LEVELS else 1800 if k.endswith("_start") else (
            28800 if k.endswith("_long") else 5400)
        if i and limit!=1800 and int(rows[i-1][5])==0 and any(x.values()):
            raise ValueError("activity after extinction")
        if limit!=2400 and name not in MUTATING and x["mutations"]:
            raise ValueError("unexpected mutation")
        if (x["ticks"]>limit or (x["alive"] and x["ticks"]!=limit) or
            x["decisions"]>512*x["ticks"] or 2*x["births"]>x["decisions"]):
            raise ValueError("invalid window")
    return rows


def load(path,reference):
    old=pair.load(reference)
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader)!=screen.HEADER:
            raise ValueError("unexpected header")
        rows=list(reader)
    m=len(STAGES)
    if len(rows)!=N*m:
        raise ValueError("incomplete panel")
    for i in range(N):
        validate(pair.seeds(i),rows[i*m:(i+1)*m])
    data={key:{k:np.array([int(r[h]) for r in rows[i::m]]) for h,k in enumerate(screen.HEADER) if k!="stage"}
          for i,key in enumerate(STAGES)}
    for arm in transport.LEVELS+["reference_start","reference"]:
        original=old["2_"+arm.replace("reference","ongoing")]
        if any(not np.array_equal(v,original[k]) for k,v in data[arm].items()):
            raise ValueError("replay mismatch")
    return data


def effects(d):
    def alive(k):
        return (d[k]["alive"]>0).astype(int)
    def bred(k):
        return d[k]["breeders"]
    return dict(
        majority=alive("intact")-.5,
        older=bred("intact")-bred("last"),
        difference=bred("intact")-bred("drop"),
        sustained=alive("ongoing_long")-.5,
        continuing=bred("ongoing_long")-bred("repeat_long"),
        cost=alive("reference_long")-alive("ongoing_long"),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--jobs",type=int,default=5)
    args=p.parse_args()
    if not args.score_only:
        screen.run(args.output,args.jobs,[pair.seeds(i) for i in range(N)],
                   Path(__file__).with_suffix(".cpp"),STAGES,screen.HEADER,validate)
    results=confirm.panel.summarize(effects(load(args.output,args.reference)),seed=116343,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
