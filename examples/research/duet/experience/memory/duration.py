"""Follow the original one-reading sources without changing risk or restart policy."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import acquire as a
else:
    import acquire as a

HASH="9dace6be00901edb31f39fa96529e26725f3489fe2caac345f33885b1d292235"
ARMS="own same strict erased ongoing control".split()
HOSTS=[x+s for x in ARMS for s in ("_start","")]
STAGES=["initial"]
for i in range(1,25):
    STAGES.append(str(i))
    if i in (12,24):
        STAGES.extend(f"{i}_{arm}" for arm in HOSTS)


def previous(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=HASH:
        raise ValueError("use the original acquire.csv")
    return a.load(path)


def validate(key,rows):
    if len(rows)!=len(STAGES) or any(len(r)!=len(a.HEADER) or r[3]!=k
                                    for r,k in zip(rows,STAGES)):
        raise ValueError("missing or unexpected stage")
    blocks=dict(zip(STAGES,rows))
    # Reuse the original validation for successive six-stage groups.
    for i in range(4):
        def as_stage(k,stage):
            return blocks[k][:3]+[stage]+blocks[k][4:]
        batch=[blocks["initial"]]+[as_stage(str(6*i+h),str(h)) for h in range(1,7)]
        if i and int(blocks[str(6*i)][8])==0 and any(map(int,batch[1][4:])):
            raise ValueError("source restarted")
        if i in (1,3):
            batch.extend(as_stage(f"{6*i+6}_{s}",s) for s in HOSTS)
        a.validate(key,batch,["initial",*a.TRAIN]+(HOSTS if i in (1,3) else []))
    return rows


def load(path,old):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=a.HEADER:
            raise ValueError("unexpected header")
        rows=list(reader)
    m=len(STAGES)
    if len(rows)!=a.N*m:
        raise ValueError("unexpected length")
    for i in range(a.N):
        validate(a.seeds(i),rows[i*m:(i+1)*m])
    data={s:{k:np.array([int(r[h]) for r in rows[i::m]])
             for h,k in enumerate(a.HEADER) if k!="stage"} for i,s in enumerate(STAGES)}
    for stage in ["initial",*a.TRAIN]:
        for k,v in data[stage].items():
            if not np.array_equal(v,old[stage][k]):
                raise ValueError(f"source mismatch {stage} {k}")
    return data


def effects(d,old):
    def alive(r):
        return (r["alive"]>0).astype(int)
    def fraction(r):
        return r["opposing"]/np.maximum(1,r["alive"])
    out={}
    for s in ("12","24"):
        out[s+"_spread"]=fraction(d[s])-fraction(d["6"])
        for arm,ctrl in zip(ARMS[::2],ARMS[1::2]):
            x=d[s+"_"+arm]
            out[s+"_"+arm+"_gain"]=alive(x)-alive(old[arm])
            out[s+"_"+arm+"_majority"]=alive(x)-.5
            out[s+"_"+arm+"_timing"]=x["breeders"]-d[s+"_"+ctrl]["breeders"]
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--acquire",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    base=previous(args.acquire)
    if not args.score_only:
        a.explore.run(args.output,args.jobs,map(a.seeds,range(a.N)),
                      Path(__file__).with_name("continue.cpp"),a.HEADER,validate)
    table=a.summarize(effects(load(args.output,base),base),seed=128992,draws=20000)
    w=csv.DictWriter(sys.stdout,list(table[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(table)
