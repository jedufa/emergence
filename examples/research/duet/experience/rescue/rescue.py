"""One-time interventions in the existing both-mutation hosts at tick 1800."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if __package__:
    from ..erosion import run
else:
    sys.path.insert(0,str(HERE.parent/"erosion"))
    import run

ARMS = ("unchanged","translate","scatter","tiles","paired","clear","sites",
        "redistribute","supplement","paired_clear")
CONTRASTS = (("translate","unchanged"), ("scatter","translate"), ("tiles","scatter"),
             ("paired","tiles"), ("clear","unchanged"), ("sites","clear"),
             ("redistribute","unchanged"), ("supplement","unchanged"),
             ("paired_clear","paired"), ("paired_clear","clear"))
SNAPSHOT = ("population negative eligible edges opposite ready eligible_neighbor total ages health "
            "resources waste impact pending occupied_stock occupied_waste hazards").split()
HEADER = ["seed","host","layout","arm",*SNAPSHOT,*["early_"+k for k in run.BASE],*run.BASE]
REPLAY = (*run.REPLAY[:6],"ongoing_start")


def keys(i,pilot):
    seed,host,dev=run.keys(i,pilot)
    return seed,host,dev if pilot else 1360000041+2203*i


def reference(root,pilot):
    """Match the prior native/training rows and mutation pause in every origin."""
    with (root/"agreement.csv").open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=run.moderate.screen.HEADER:
            raise ValueError("unexpected prior schema")
        training=[r for r in reader if r[4] in REPLAY]
    with (root/"assays.csv").open() as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=run.AHEAD:
            raise ValueError("unexpected assay schema")
        pauses=[x for x in reader if x["arm"]=="both" and x["stop"]=="1800" and x["mode"]=="pause"]
    count=4 if pilot else run.moderate.N
    if len(pauses)!=count or len(training)!=count*len(REPLAY):
        raise ValueError("incomplete erosion panel")
    out=[]
    for i,base in enumerate(pauses):
        seed,host,_=keys(i,pilot)
        group=training[i*7:i*7+7]
        if (any(r[:5]!=list(map(str,(seed,host,8,8,stage))) for r,stage in zip(group,REPLAY))
                or (int(base["seed"]),int(base["host"]),int(base["receiver"]))!=(seed,host,host)
                or base["available"]!=group[-1][5]):
            raise ValueError("mismatched origin")
        out.append((group,base))
    return out


def validate(key,rows,expected):
    replay,control=expected
    if rows[:7]!=replay or len(rows)!=7+len(ARMS):
        raise ValueError("wrong source or pre-intervention trajectory")
    out={}
    for arm,row in zip(ARMS,rows[7:]):
        if row[:5]!=["R",*map(str,key),arm] or len(row)!=len(HEADER)+1:
            raise ValueError("wrong assignment")
        x=run.as_record(HEADER,row[1:])
        out[arm]=x
        n=x["population"]
        if (n!=int(control["available"]) or x["negative"]>n or x["hazards"]>n
                or not x["ready"]<=x["opposite"]<=x["edges"]<=2*n
                or not x["eligible_neighbor"]<=x["eligible"]<=n
                or x["eligible_neighbor"]>2*x["ready"]
                or x["occupied_stock"]>x["resources"] or x["occupied_waste"]>x["waste"]
                or x["total"]<n or (not n and any(x[k] for k in SNAPSHOT))):
            raise ValueError("impossible starting census")
        for prefix,t in (("early_",128),("",5400)):
            values={k:x[prefix+k] for k in run.BASE}
            run.check_metrics(values,n,t)
            if values["mutations"]:
                raise ValueError("intervention mutated")
        if (any(x[k]<x["early_"+k] for k in run.BASE[1:]) or
                (x["early_alive"]==0 and any(x[k]!=x["early_"+k] for k in run.BASE))):
            raise ValueError("inconsistent observation windows")
        baseline=out["unchanged"]
        if x["total"]!=baseline["total"]+(30*n if arm=="supplement" else 0):
            raise ValueError("energy changed incorrectly")

        def same(fields,other=baseline):
            if any(x[k]!=other[k] for k in fields):
                raise ValueError(f"{arm} did not preserve {fields}")

        same(("negative","ages","health"))
        if arm not in ("redistribute","supplement"):
            same(("eligible",))
        if arm!="sites":
            same(("resources",))
        if arm in ("clear","sites","paired_clear"):
            if x["waste"] or x["pending"] or x["impact"]:
                raise ValueError("damage not cleared")
        else:
            same(("waste","impact","pending"))
        if arm in ("translate","clear","sites"):
            same(("edges","opposite","ready","eligible_neighbor"))
        if arm in ("redistribute","supplement"):
            same(("edges","opposite","occupied_stock","occupied_waste","hazards"))
        if arm in ("paired","paired_clear"):
            same(("edges","occupied_stock","hazards"),out["tiles"])
            if x["opposite"]<min(x["negative"],n-x["negative"]):
                raise ValueError("failed to match available types")
        if arm=="paired":
            same(("occupied_waste",),out["tiles"])
        if arm=="paired_clear":
            same(("opposite","ready","eligible_neighbor"),out["paired"])
        if arm=="unchanged" and any(x[k]!=int(control[k]) for k in run.BASE):
            raise ValueError("previous mutation pause mismatch")
    return out


def panel(root,reference_rows,pilot,jobs,read):
    if read:
        result=[]
        for i,expected in enumerate(reference_rows):
            with (root/f"{i:03}.csv").open() as f:
                result.append(validate(keys(i,pilot),list(csv.reader(f)),expected))
        return result
    root.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        exe=Path(tmp).resolve()/"rescue"
        subprocess.run(run.moderate.screen.FLAGS+[HERE/"rescue.cpp","-o",exe],check=True)
        def one(i):
            key=keys(i,pilot)
            text=subprocess.check_output([exe],input=" ".join(map(str,key))+"\n",text=True)
            result=validate(key,list(csv.reader(text.splitlines())),reference_rows[i])
            (root/f"{i:03}.csv").write_text(text)
            return result
        data=[]
        begin=time.monotonic()
        with ThreadPoolExecutor(jobs) as pool:
            for i,block in enumerate(pool.map(one,range(len(reference_rows)))):
                data.append(block)
                print(f"{i+1}/{len(reference_rows)} origins in {time.monotonic()-begin:.1f}s",flush=True)
        return data


def effects(data):
    result={}
    for a,b in CONTRASTS:
        result[a+"_minus_"+b+"_breeders"]=np.array([x[a]["breeders"]-x[b]["breeders"] for x in data])
        result[a+"_minus_"+b+"_survival"]=np.array([int(x[a]["alive"]>0)-int(x[b]["alive"]>0) for x in data])
    return result


def summarize(data):
    for arm in ARMS:
        all_rows=[d[arm] for d in data]
        live=[d for d in data if d[arm]["population"]]
        recovered=sum(d["unchanged"]["alive"]==0 and d[arm]["alive"]>0 for d in live)
        lost=sum(d["unchanged"]["alive"]>0 and d[arm]["alive"]==0 for d in live)
        stats=dict(arm=arm,n=len(data),available=len(live),survived=sum(x["alive"]>0 for x in all_rows),
                   recovered=recovered,lost=lost)
        for k in ("population","edges","opposite","eligible","ready","eligible_neighbor","total",
                  "resources","waste","impact","pending","occupied_stock","occupied_waste","hazards",
                  "early_births","births","breeders","earned","lost","alive"):
            name="harvest_loss" if k=="lost" else k
            stats[name]=mean(x[k] for x in all_rows)
        yield stats


def export(root,data,pilot):
    def write(name,items):
        rows=list(items)
        with (root/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    write("panel.csv",(x[arm] for x in data for arm in ARMS))
    write("summary.csv",summarize(data))
    if not pilot:
        write("effects.csv",run.moderate.confirm.panel.summarize(effects(data),seed=1362551,draws=20000))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--erosion",type=Path,required=True)
    p.add_argument("--jobs",type=int,choices=(1,2),default=2)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    prior=reference(args.erosion,args.pilot)
    export(args.root,panel(args.root,prior,args.pilot,args.jobs,args.read),args.pilot)
