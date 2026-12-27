"""Independent confirmation under constant moderate risk."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import screen, confirm
else:
    import screen, confirm

N=96
ARMS="reference single intact last drop ongoing repeat".split()
MUTATING={"ongoing","repeat"}
PHASES=list("123456")
STAGES=PHASES+[name+suffix for name in ARMS for suffix in ("_start","")]


def seeds(i):
    return 1200000041+2113*i,1210000043+2143*i,8,8


def validate(key,rows,stages=STAGES):
    screen.validate(key,rows,stages)
    for i,k in enumerate(stages):
        name=k.split("_")[0]
        x=dict(zip(screen.HEADER[5:],map(int,rows[i][5:])))
        limit=2400 if name in PHASES else 1800 if k.endswith("_start") else 5400
        if i and limit!=1800 and int(rows[i-1][5])==0 and any(x.values()):
            raise ValueError("activity after extinction")
        if limit!=2400 and name not in MUTATING and x["mutations"]:
            raise ValueError("unexpected mutation")
        if (x["ticks"]>limit or (x["alive"] and x["ticks"]!=limit) or
            x["decisions"]>512*x["ticks"] or 2*x["births"]>x["decisions"]):
            raise ValueError("invalid window")
    return rows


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
    data={key:{k:np.array([int(r[h]) for r in rows[i::m]]) for h,k in enumerate(screen.HEADER) if k!="stage"}
          for i,key in enumerate(STAGES)}
    return data


def effects(d):
    def alive(k):
        return (d[k]["alive"]>0).astype(int)
    def bred(k):
        return d[k]["breeders"]
    return dict(
        ordinary=alive("reference")-.5,
        single=bred("reference")-bred("single"),
        complete=alive("intact")-.5,
        earlier=bred("intact")-bred("last"),
        difference=bred("intact")-bred("drop"),
        maintained=alive("ongoing")-.5,
        continuing=bred("ongoing")-bred("repeat"),
        cost=alive("reference")-alive("intact"),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--jobs",type=int,default=5)
    args=p.parse_args()
    if not args.score_only:
        screen.run(args.output,args.jobs,[seeds(i) for i in range(N)],
                   Path(__file__).with_suffix(".cpp"),STAGES,screen.HEADER,validate)
    results=confirm.panel.summarize(effects(load(args.output)),seed=120781,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
