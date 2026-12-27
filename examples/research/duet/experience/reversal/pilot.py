"""Four old keys only, no overlap with the later inference panel."""
from pathlib import Path
from statistics import mean
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import subprocess
import tempfile
from itertools import product
if __package__:
    from .build import build
else:
    from build import build

METRICS=("alive births breeders mutations ticks decisions risk gathers risky good bad earned lost first "
         "checked pairs visible up down both neither steady changed altered matched prefer avoid stable absent coded inexact").split()
HEADER="seed k steps cut pattern epoch condition".split()+METRICS
OLD=tuple(1050000013+2111*i for i in range(4))
GRIDS={"viable":(3840,3,(4,6,8,10),(1,),("A","B")),
       "gap":(3840,3,(5,),(1,),("A","B")),
       "change":(4800,9,(5,4),(0,),("AAABBBAAA","BBBAAABBB"))}


def run(root,grid):
    steps,n,ks,cuts,conditions=GRIDS[grid]
    root.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=root.resolve()) as tmp:
        exe=build(Path(tmp))
        def one(case):
            k,seed,cut,condition=case
            raw=subprocess.check_output([exe],input=f"{seed} {k} {steps} {n} {cut} {condition}\n",text=True)
            rows=list(csv.reader(raw.splitlines()))
            assert len(rows)==n and all(len(row)==len(HEADER) for row in rows)
            return rows
        with ThreadPoolExecutor(2) as pool, (root/(grid+".csv")).open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one,product(ks,OLD,cuts,conditions)):
                writer.writerows(batch)
                f.flush()


def score(root,grid):
    with (root/(grid+".csv")).open() as f:
        rows=list(csv.DictReader(f))
    steps,n,ks,cuts,conditions=GRIDS[grid]
    print("k/32 cut schedule epoch viable breeding average_alive breeders response")
    for k,cut,pattern,epoch in product(ks,cuts,conditions,range(1,n+1)):
        sub=[r for r in rows if (int(r["k"]),int(r["cut"]),r["pattern"],int(r["epoch"]))==(k,cut,pattern,epoch)]
        if len(sub)!=4: raise ValueError("incomplete development set")
        print(k,cut,pattern,epoch,sum(int(x["alive"])>0 for x in sub),sum(int(x["breeders"])>0 for x in sub),
              round(mean(int(x["alive"]) for x in sub)),round(mean(int(x["breeders"]) for x in sub)),
              round(mean((int(x["prefer"])-int(x["avoid"]))/max(1,int(x["matched"])) for x in sub),3))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("grid",choices=GRIDS)
    p.add_argument("--score",action="store_true")
    args=p.parse_args()
    if not args.score: run(args.root,args.grid)
    score(args.root,args.grid)
