"""Can selection build a useful comparison from two energy levels?"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import screen, confirm, transport, earned
else:
    import screen, confirm, transport, earned

N=96
HEADER=confirm.HEADER
ARMS="own last first cut ongoing blind swap food drop keep iid ongoing_last".split()


def labels(sensor,arms):
    for k in transport.LEVELS:
        yield f"{sensor}_{k}"
    for k in arms:
        yield f"{sensor}_{k}_start"
        yield f"{sensor}_{k}"


STAGES=list(labels(2,ARMS))
DEVELOP=[k for sensor in range(1,5) for k in labels(sensor,ARMS[:5])]


def seeds(i):
    return 1160000027+2113*i,1170000031+2143*i,8,8


def validate(key,rows,stages=STAGES):
    if any(len(r)!=len(HEADER) for r in rows):
        raise ValueError("unexpected columns")
    earned.validate(key,[r[:-6] for r in rows],stages)
    for row,k in zip(rows,stages):
        checked,paired,*bins=map(int,row[-6:])
        if k in ("2_own","2_own_start"):
            if (not 0<=paired<=checked<=int(row[10]) or min(bins)<0 or sum(bins)!=paired
                or (int(row[5]) and not checked)):
                raise ValueError("invalid matched sample")
        elif any([checked,paired,*bins]):
            raise ValueError("misplaced audit")
    return rows


def development(output,jobs):
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"pilot"
        subprocess.run(screen.FLAGS+["-DDEVELOP",Path(__file__).with_suffix(".cpp"),"-o",exe],check=True)
        def one(i):
            key=(1050000013+2111*i,1060000019+2179*i,8,8)
            batch=subprocess.check_output([exe],input=" ".join(map(str,key))+"\n",text=True)
            return earned.validate(key,list(csv.reader(batch.splitlines())),DEVELOP)
        with output.open("x",newline="") as f, ThreadPoolExecutor(jobs) as pool:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(screen.HEADER)
            for block in pool.map(one,range(4)):
                w.writerows(block)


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
        return (d["2_"+k]["alive"]>0).astype(int)
    def bred(k):
        return d["2_"+k]["breeders"]
    v=d["2_own"]
    return dict(
        majority=alive("own")-0.5,
        ongoing=alive("ongoing")-0.5,
        single=bred("own")-np.maximum.reduce([bred(k) for k in ("first","last","blind")]),
        order=bred("own")-bred("swap"),
        live=(v["up"]-v["down"])/np.maximum(1,v["paired"]),
        harvest=bred("own")-bred("food"),
        drop=bred("own")-bred("drop"),
        keep=bred("keep")-bred("last"),
        older=bred("own")-bred("cut"),
        predictable=alive("own")-alive("iid"),
        continuing=bred("ongoing")-bred("ongoing_last"),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--score-only",action="store_true")
    group.add_argument("--development",action="store_true")
    args=p.parse_args()
    if args.development:
        development(args.output,args.jobs)
        sys.exit()
    if not args.score_only:
        run(args.output,args.jobs,[seeds(i) for i in range(N)])
    results=confirm.panel.summarize(effects(load(args.output)),seed=116147,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
