"""Reciprocal competitions with a label inherited on the actual circuit chromosome."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import pilot as p
    from ..memory import duration as d
else:
    import pilot as p
    import duration as d

ARMS=("rare marker single single_marker equal equal_marker reverse resident linked cut").split()
GEN="seed host units test period arm t".split()
HEADER=[*GEN,*p.MIX,*p.e.OBS]
TIMES=[0,600,1800,3600]
LENGTHS=[1,8,32]


def cases(old):
    for i in range(d.a.N):
        if old["6"]["alive"][i]:
            yield d.a.seeds(i)[0],1320000121+2371*i,2,0


def validate(key,rows):
    levels=[8] if key[3] else LENGTHS
    if len(rows)!=len(levels)*len(ARMS)*len(TIMES):
        raise ValueError("unexpected row count")
    q=iter(rows)
    for length in levels:
        neutral={}
        for arm in ARMS:
            prev=None
            for t,steps in zip(TIMES,(0,600,1200,1800)):
                row=next(q)
                if len(row)!=len(HEADER) or row[:7]!=list(map(str,(*key,length,arm,t))):
                    raise ValueError("unexpected treatment key")
                x=dict(zip(HEADER[7:],map(int,row[7:])))
                m,c,b,y,h,j=(x[k] for k in p.MIX)
                if (min(x.values())<0 or m!=c+b or not b<=c<=x["alive"] or
                        j>b or h>c-b or h+j>y or y-h-j>x["alive"]-c):
                    raise ValueError("invalid marker or carrier census")
                if t:
                    p.e.validate_counts(x,steps,False,False)
                    if ((not prev["alive"] and any(x.values())) or
                        (not prev["marked"] and m) or (prev["marked"]==2*prev["alive"]
                         and m!=2*x["alive"])):
                        raise ValueError("individuals or chromosomes reappeared")
                else:
                    copies=256 if arm.startswith("equal") else 32
                    if (m!=copies or c!=(copies if arm.startswith("single") else copies//2)
                            or x["alive"]!=256 or any(x[k] for k in p.e.OBS if k!="alive")):
                        raise ValueError("wrong starting condition")
                if arm in {"marker","single_marker","equal_marker"}:
                    counts=[x[k] for k in p.e.OBS]
                    if y or x["changed"] or neutral.setdefault(t,counts)!=counts:
                        raise ValueError("nonneutral label")
                if x["altered"] or (arm=="cut" and y):
                    raise ValueError("invalid intervention")
                prev=x
    return rows


def load(path,old):
    keys=list(cases(old))
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=HEADER:
            raise ValueError("unexpected header")
        rows=list(reader)
    m=len(ARMS)*len(TIMES)*len(LENGTHS)
    if len(rows)!=len(keys)*m:
        raise ValueError("incomplete spread panel")
    for i,key in enumerate(keys):
        validate(key,rows[i*m:(i+1)*m])
    data={}
    for j in range(m):
        r=rows[j]
        data[int(r[4]),r[5],int(r[6])]={k:np.array([int(row[h]) for row in rows[j::m]])
                                        for h,k in enumerate(HEADER) if k!="arm"}
    return data


def frequency(x):
    return x["marked"]/np.maximum(1,2*x["alive"])


def effects(data):
    def row(period,arm):
        return data[period,arm,3600]
    def delta(period,arm,ref):
        return frequency(row(period,arm))-frequency(row(period,ref))
    out={}
    for period,arm,ref in [(1,"rare","marker"),(8,"rare","marker"),(32,"rare","marker"),
                           (8,"single","single_marker"),(8,"reverse","resident"),(8,"linked","cut")]:
        label=f"p{period}_{arm}_"
        out[label+"start"]=frequency(row(period,arm))-1/16
        out[label+"marker"]=delta(period,arm,ref)
        out[label+"copies"]=row(period,arm)["marked"]-row(period,ref)["marked"]
    out["half"]=delta(8,"equal","equal_marker")
    out["persistence"]=delta(8,"rare","marker")-delta(1,"rare","marker")
    out["extension"]=delta(32,"rare","marker")-delta(8,"rare","marker")
    out["distribution"]=delta(8,"single","single_marker")-delta(8,"rare","marker")
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--acquire",type=Path,required=True)
    cli.add_argument("--score-only",action="store_true")
    cli.add_argument("--jobs",type=int,default=2)
    args=cli.parse_args()
    base=d.previous(args.acquire)
    if not args.score_only:
        p.e.run(args.output,args.jobs,cases(base),Path(__file__).with_suffix(".cpp"),HEADER,validate)
    table=d.a.summarize(effects(load(args.output,base)),seed=132336,draws=20000)
    writer=csv.DictWriter(sys.stdout,list(table[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
