"""Reproduce the exploratory screen, excluding all confirmation origins."""
import argparse
from pathlib import Path
import csv

if __package__:
    from .run import Pathway, development, run, load, STAGES
else:
    from run import Pathway, development, run, load, STAGES

CORE = dict(
    standard=Pathway(31,32), strict=Pathway(60,32), adjusted=Pathway(60,64),
    adjusted30=Pathway(60,64,1), policy=Pathway(31,64), strict30=Pathway(60,32,1),
    static32=Pathway(60,32,frozen=1), static64=Pathway(60,64,frozen=1),
    cut56=Pathway(60,56), cut72=Pathway(60,72), cut88=Pathway(60,88),
    static64low=Pathway(60,64,1,1), cut56low=Pathway(60,56,1), cut72low=Pathway(60,72,1),
)
EXTRA = {f"slope{s}":Pathway(60,64,slope=s) for s in (4,8,12,16,24,48,64,96,124)}
EXTRA.update({f"mu{m}":Pathway(60,64,mu=m) for m in (1,2,4,16,32,64)})
EXTRA.update({f"risk{r}":Pathway(60,64,risks=(r,)*6) for r in (96,128,160,192,208)})
LEVELS = [(96,128,160,192,224,224), (128,128,160,192,224,224), (128,)*4+(224,224),
          (128,)*6, (160,)*6, (144,)*6, (128,)*3+(160,)*3, (128,)*3+(160,192,224)]
RESCUE = {f"levels{i}low{low}":Pathway(60,64,low,risks=levels)
          for low in (0,1) for i,levels in enumerate(LEVELS)}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--set",choices=("core","extra","rescue"),default="core")
    args=p.parse_args()
    paths={"core":CORE,"extra":EXTRA,"rescue":RESCUE}[args.set]
    keys=[development(i) for i in range(4)]
    if not args.score_only:
        run(args.output,keys,paths,args.jobs)
    data=load(args.output,keys,paths)
    for name in paths:
        print(name, *(sum(data[name,s]["alive"]>0) for s in STAGES))
