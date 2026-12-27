"""Prospective study of energy feedback under conservative waste transport."""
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
SITES=(0,1,4)
ARMS="ordinary extra flux".split()
EXTRA="blind inverted random immediate ongoing ongoing_blind pay31 pay61 pay100 blind61".split()
LEVELS="128 224 288 320 352 384".split()


def labels():
    for law in SITES:
        for stage in LEVELS:
            yield f"{law}_{stage}"
        for k in ARMS+(EXTRA if law==4 else []):
            yield f"{law}_{k}_start"
            yield f"{law}_{k}"


STAGES=list(labels())


def seeds(i):
    return 1090000011+2113*i,1100000023+2143*i,8,8


def validate(key,rows,stages=STAGES):
    screen.validate(key,rows,stages)
    previous=None
    for row,k in zip(rows,stages):
        name=k.split("_",1)[1]
        x=dict(zip(screen.HEADER[5:],map(int,row[5:])))
        limit=2400 if name in LEVELS else 1800 if name.endswith("_start") else 5400
        if limit==5400 and previous["alive"]==0 and (x["ticks"] or x["alive"]):
            raise ValueError("extinct recipient restarted")
        if limit!=2400 and not name.startswith("ongoing") and x["mutations"]:
            raise ValueError("unexpected mutation")
        if (x["ticks"]>limit or (x["alive"] and x["ticks"]!=limit) or
            x["decisions"]>512*x["ticks"] or 2*x["births"]>x["decisions"]):
            raise ValueError("invalid window")
        previous=x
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
        return d["4_"+k]["breeders"]
    return dict(
        majority=alive("4_flux")-0.5,
        all_ordinary=alive("4_flux")-alive("0_ordinary"),
        training=alive("4_flux")-alive("0_flux"),
        recipient=alive("4_flux")-alive("4_ordinary"),
        feedback=bred("flux")-np.maximum.reduce([bred(k) for k in ("blind","inverted","random")]),
        older=bred("flux")-bred("immediate"),
        ongoing=alive("4_ongoing")-0.5,
        continuing_feedback=bred("ongoing")-bred("ongoing_blind"),
        threshold=bred("pay61")-bred("blind61"),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    if not args.score_only:
        run(args.output,args.jobs,[seeds(i) for i in range(N)])
    results=confirm.panel.summarize(effects(load(args.output)),seed=109631,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
