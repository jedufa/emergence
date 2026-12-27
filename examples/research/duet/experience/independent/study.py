"""Confirm self-funded acquisition from a single raw reading on paired origins."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from .compiler import build
    from .pilot import old
    from ....delay.paired import summarize
else:
    from compiler import build
    from pilot import old
    sys.path.insert(0,str(Path(__file__).resolve().parents[3] / "delay"))
    from paired import summarize

N, MODEL, RISK, PHASES = 96, 0, 144, 24
EARLY = 6
ARMS = "intact ongoing same cut drop keep same_on cut_on drop_on reserve".split()
IDENTITY = "seed host model risk phase stage connected cycles compares varied".split()
PAYMENT = ("alive384 alive1024 founders founder_first founder_gain direct reached_direct "
           "ready_direct paired_direct first_direct max_direct gap gathers_gap rest_gap "
           "reached ready paired repeat prior gain full exact age least most").split()
METRICS = ("units alive births breeders mutations ticks decisions risk_sites gathers risky "
           "good bad earned lost first checked pairs visible up down both neither steady changed "
           "altered matched prefer avoid stable absent coded inexact").split()
HEADER = IDENTITY + PAYMENT + METRICS


def seeds(i):
    if i not in range(N):
        raise ValueError("outside the fresh cohort")
    return 1340000011+2111*i, 1350000031+2179*i


def layout(phases):
    for k in range(1,phases+1):
        yield k, "source"
        if k in (EARLY,phases):
            for name in ARMS if k==phases else ARMS[:2]:
                yield k, name+"_start"
                yield k, name


def validate(key,rows,phases=PHASES):
    order=list(layout(phases))
    if len(rows)!=len(order) or any(len(r)!=len(HEADER) for r in rows):
        raise ValueError("incomplete case")
    donor=256
    for (phase,stage),row in zip(order,rows):
        if row[:6]!=list(map(str,(*key,MODEL,RISK,phase,stage))):
            raise ValueError("identity or stage mismatch")
        x={k:int(v) for k,v in zip(HEADER,row) if k!="stage"}
        new=stage.endswith("_start")
        arm=stage.removesuffix("_start")
        source=stage=="source"
        if source:
            previous=donor
        elif new:
            previous=256 if donor else 0
        fresh=new or (source and phase==1)
        steps=2400 if source else 1800 if new else 5400
        mutable=source or arm=="ongoing" or arm.endswith("_on")
        live,births,n,t=x["alive"],x["births"],x["breeders"],x["ticks"]
        if (min(v for k,v in x.items() if k!="founder_gain")<0 or x["units"]!=2
                or x["cycles"] or not x["varied"]<=x["compares"]<=x["connected"]<=live<=512
                or x["founders"]!=(previous if fresh else 0) or x["founder_first"]>x["founders"]
                or live>previous+births or bool(t)!=bool(previous) or t>steps or live and t!=steps
                or max(x["alive384"],x["alive1024"])>512
                or (t<384 and x["alive384"]) or (t<1024 and x["alive1024"])
                or (not mutable and x["mutations"])):
            raise ValueError(f"{key} {stage} invalid demography")
        if (not t<=x["decisions"]<=512*t or 2*births>x["decisions"]
                or x["steady"]+x["changed"]!=x["decisions"]+live-previous-births
                or x["gathers"]>x["decisions"] or x["risk_sites"]>x["decisions"]
                or not x["bad"]<=x["risky"]<=min(x["gathers"],x["risk_sites"])
                or x["good"]>x["gathers"]-x["risky"]):
            raise ValueError(f"{key} {stage} invalid decision counts")
        if (x["first"]!=n or x["full"]!=n or x["exact"]>n
                or not x["first_direct"]<=x["paired_direct"]<=x["ready_direct"]
                <=x["reached_direct"]<=x["direct"]<=births
                or (not fresh and x["direct"]) or x["first_direct"]>n
                or not n<=x["paired"]<=x["ready"]<=x["reached"]<=births
                or 2*births!=n+x["repeat"]+x["prior"]+x["founder_first"]
                or x["gathers_gap"]+x["rest_gap"]>x["gap"]
                or not n*x["least"]<=x["gain"]<=n*x["most"]
                or (n>0 and x["least"]<30) or (not n and (x["least"] or x["most"]))
                or not n<=x["age"]<=511*n
                or (stage!="reserve_start" and x["founder_gain"]<30*x["founder_first"])):
            raise ValueError(f"{key} {stage} invalid payments")
        if (x["checked"]>x["decisions"] or x["pairs"]!=x["visible"]
                or max(x["pairs"],x["matched"])>x["checked"]
                or x["pairs"]!=x["up"]+x["down"]+x["both"]+x["neither"]
                or x["matched"]!=x["prefer"]+x["avoid"]+x["stable"]+x["absent"]
                or not x["inexact"]<=x["coded"]<=x["matched"]
                or x["altered"]>x["decisions"]
                or (arm not in ("intact","cut") and x["checked"])
                or (arm=="cut" and x["prefer"]+x["avoid"]+x["coded"])):
            raise ValueError(f"{key} {stage} invalid matched choices")
        previous=live
        if source:
            donor=live
    return rows


def run(output, keys, jobs):
    with tempfile.TemporaryDirectory(dir=output.resolve().parent) as tmp:
        exe=build(Path(tmp))
        def one(key):
            text=" ".join(map(str,(*key,MODEL,RISK,PHASES)))+"\n"
            raw=subprocess.check_output([exe],input=text,text=True)
            return validate(key,list(csv.reader(raw.splitlines())))
        with ThreadPoolExecutor(jobs) as pool, output.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one,keys):
                writer.writerows(batch)
                f.flush()


def load(path,keys):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=HEADER:
            raise ValueError("unknown header")
        rows=list(reader)
    order=list(layout(PHASES))
    m=len(order)
    if len(rows)!=m*len(keys):
        raise ValueError("incomplete cohort")
    for j,key in enumerate(keys):
        validate(key,rows[j*m:(j+1)*m])
    return {stage:{k:np.array([int(r[h]) for r in rows[i::m]])
                   for h,k in enumerate(HEADER) if k!="stage"}
            for i,stage in enumerate(order)}


def effects(data):
    def survive(name,phase=PHASES):
        return (data[phase,name]["alive"]>0).astype(int)

    def gain(arm,*controls):
        return data[PHASES,arm]["breeders"]-np.maximum.reduce(
            [data[PHASES,c]["breeders"] for c in controls])

    x=data[PHASES,"intact"]
    return dict(
        ongoing=survive("ongoing")-.5,
        ongoing_memory=gain("ongoing","same_on","cut_on"),
        ongoing_delta=gain("ongoing","drop_on"),
        frozen=survive("intact")-.5,
        frozen_memory=gain("intact","same","cut"),
        frozen_delta=gain("intact","drop"),
        isolated=gain("keep","same","cut"),
        choice=(x["prefer"]-x["avoid"])/np.maximum(x["matched"],1),
        longer=survive("ongoing")-survive("ongoing",EARLY),
        frozen_longer=survive("intact")-survive("intact",EARLY),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--development",action="store_true",help="validate on four old origins only")
    args=p.parse_args()
    keys=[old(i) for i in range(4)] if args.development else [seeds(i) for i in range(N)]
    if not args.score_only:
        run(args.output,keys,args.jobs)
    data=load(args.output,keys)
    if args.development:
        print("Validated the four development cases.")
    else:
        results=summarize(effects(data),seed=134771,draws=20000)
        writer=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
