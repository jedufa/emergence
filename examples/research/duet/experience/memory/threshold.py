"""An independently selected current-level alternative on known paired origins."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import acquire as a
    from ..independent import study
else:
    import acquire as a
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"independent"))
    import study

HEADER=["seed","host","units","stage",*a.explore.OBS,*a.EXTRA]
STAGES=([f"source{i}" for i in range(1,7)]+["early_start","early"]+
        [f"source{i}" for i in range(7,25)]+["late_start","late"])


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
                or x["steady"]+x["changed"]!=x["decisions"]+x["alive"]-prev-x["births"]
                or x["altered"] or any(x[k] for k in a.EXTRA)):
            raise ValueError("invalid timeline")
        prev=x["alive"]
        if source:
            donor=prev
    return rows


def load(path):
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
    return {s:{k:np.array([int(r[h]) for r in rows[i::m]]) for h,k in enumerate(HEADER)
               if k!="stage"} for i,s in enumerate(STAGES)}


def effects(d,ref):
    def live(r):
        return (r["alive"]>0).astype(int)
    out={}
    for phase,name in ((6,"early"),(24,"late")):
        main=ref[phase,"ongoing"]
        out[name+"_source"]=live(ref[phase,"source"])-live(d[f"source{phase}"])
        out[name+"_host"]=live(main)-live(d[name])
        out[name+"_breeders"]=main["breeders"]-d[name]["breeders"]
    out["interaction"]=out["late_host"]-out["early_host"]
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--independent",type=Path,required=True)
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--score-only",action="store_true")
    args=cli.parse_args()
    ref=study.load(args.independent,[k[:2] for k in cases()])
    if not args.score_only:
        a.explore.run(args.output,args.jobs,cases(),Path(__file__).with_suffix(".cpp"),HEADER,validate)
    table=a.summarize(effects(load(args.output),ref),seed=190204,draws=20000)
    w=csv.DictWriter(sys.stdout,list(table[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(table)
