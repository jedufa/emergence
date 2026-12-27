"""Replay the 14,400-tick checkpoint with the earlier observer-free population type."""
import argparse
import csv
from pathlib import Path
if __package__:
    from . import selection as s
    from ..memory import flexible as f
else:
    import selection as s
    import flexible as f

FIELDS=f.a.explore.OBS+f.a.EXTRA
COMMON=(*s.a.TRAIN,"own_start","own","same_start","same","ongoing_start","ongoing",
        "control_start","control")


def check(source,output):
    data=s.load(source)
    raw=[(seed,host,n,1) for seed,host,n,period in s.cases() if period==8]
    with output.open() as file:
        reader=csv.reader(file)
        if next(reader,None)!=f.HEADER:
            raise ValueError("wrong replay header")
        rows=list(reader)
    m=len(f.stages(1))
    if len(rows)!=s.N*m:
        raise ValueError("incomplete replay")
    for i,k in enumerate(raw):
        batch=f.validate(k,rows[i*m:(i+1)*m])
        for r in batch:
            stage=r[4]
            if stage not in COMMON:
                continue
            x=data[8,int(stage),"train"] if stage in s.a.TRAIN else data[8,6,stage]
            for field in [*FIELDS,"path","loop"]:
                name="active_"+field if field in {"path","loop"} else field
                if x[name][i]!=int(r[f.HEADER.index(field)]):
                    raise ValueError(f"disagreement at {i} {stage} {field}")
    return len(COMMON)*s.N


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--score-only",action="store_true")
    cli.add_argument("--jobs",type=int,default=2)
    args=cli.parse_args()
    if not args.score_only:
        cases=[(seed,host,n,1) for seed,host,n,period in s.cases() if period==8]
        s.a.explore.run(args.output,args.jobs,cases,Path(f.__file__).with_name("open.cpp"),
                        f.HEADER,f.validate)
    print("Matching population records",check(args.source,args.output))
