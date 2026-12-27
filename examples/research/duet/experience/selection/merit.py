"""Is the trained circuit needed on its own selected native background?"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from ..memory import acquire as a
    from ..independent import study
else:
    sys.path[:0]=[str(Path(__file__).resolve().parents[1]/f) for f in ("memory","independent")]
    import acquire as a
    import study

SILENT=["s"+str(i) for i in range(4)]
ARMS=["ongoing",*SILENT,"mixed","split","food","other","iid","iidfood","iidother"]
FIELDS=[*a.explore.OBS,*a.EXTRA]
HEADER=["seed","host","units","stage",
        *(m+"_"+k for m in ["active",*SILENT] for k in ("path","gather")),*FIELDS]
STAGES=([f"source{k}" for k in range(1,25)]+[b+s for b in ARMS for s in ("_start","")])


def cases():
    return [(*study.seeds(i),2) for i in range(study.N)]


def validate(key,rows):
    if len(rows)!=len(STAGES):
        raise ValueError("incomplete case")
    donor=256
    for stage,r in zip(STAGES,rows):
        if len(r)!=len(HEADER) or r[:4]!=list(map(str,(*key,stage))):
            raise ValueError("wrong identity")
        x=dict(zip(HEADER[4:],map(int,r[4:])))
        source=stage.startswith("source")
        warm=stage.endswith("_start")
        if source:
            prev=donor
        elif warm:
            prev=256 if donor else 0
        a.explore.validate_counts(x,2400 if source else 1800 if warm else 5400,True,False)
        if (min(x.values())<0 or (not prev and any(x.values())) or bool(prev)!=bool(x["ticks"])
                or (x["altered"] and "food" not in stage and "other" not in stage)
                or any(x[k] for k in a.EXTRA)):
            raise ValueError("invalid timeline")
        for m in ["active",*SILENT]:
            limit=x["alive"] if (source or m=="active") else 0
            if not x[m+"_gather"]<=x[m+"_path"]<=limit:
                raise ValueError("inconsistent census")
        prev=x["alive"]
        if source:
            donor=prev
    return rows


def load(path,reference):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=HEADER:
            raise ValueError("unexpected header")
        rows=list(reader)
    m=len(STAGES)
    if len(rows)!=m*study.N:
        raise ValueError("wrong number of rows")
    for j,key in enumerate(cases()):
        validate(key,rows[j*m:(j+1)*m])
    data={s:{k:np.array([int(r[h]) for r in rows[i::m]]) for h,k in enumerate(HEADER)
             if k!="stage"} for i,s in enumerate(STAGES)}
    records=study.load(reference,[k[:2] for k in cases()])
    for name in STAGES[:26]:
        original=records[(int(name[6:]),"source") if name.startswith("source") else (24,name)]
        for field in ("seed","host","units","active_path",*FIELDS):
            key={"active_path":"compares","risk":"risk_sites"}.get(field,field)
            if not np.array_equal(data[name][field],original[key]):
                raise ValueError(f"{name} disagrees with original {key}")
    return data


def effects(data):
    def contrast(f):
        return f("active")-np.mean([f(v) for v in SILENT],axis=0)
    def live(name):
        return (data[name]["alive"]>0).astype(int)
    out={}
    for t in (6,24):
        src=data["source"+str(t)]
        for field in ("path","gather"):
            out[field+str(t)]=contrast(lambda arm:src[arm+"_"+field]/np.maximum(src["alive"],1))
    for arm in ("silent","mixed","split"):
        for name,f in (("survival",live),("breeders",lambda k:data[k]["breeders"])):
            control=np.mean([f(v) for v in SILENT],axis=0) if arm=="silent" else f(arm)
            out[name+"_"+arm]=f("ongoing")-control
    for name,f in (("survival",live),("breeders",lambda k:data[k]["breeders"])):
        short=f("iidother")-f("iidfood")
        long=f("other")-f("food")
        out[name+"_selective"]=long
        out[name+"_independent"]=short
        out[name+"_interaction"]=long-short
        out[name+"_harvest"]=f("ongoing")-f("food")
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--independent",type=Path,required=True)
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--score-only",action="store_true")
    args=cli.parse_args()
    if not args.score_only:
        a.explore.run(args.output,args.jobs,cases(),Path(__file__).with_suffix(".cpp"),HEADER,validate)
    table=a.summarize(effects(load(args.output,args.independent)),seed=190051,draws=20000)
    w=csv.DictWriter(sys.stdout,list(table[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(table)
