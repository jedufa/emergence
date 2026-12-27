"""Whole-origin runner and reader for W32 sign switches."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import tempfile
import subprocess
import time

if __package__:
    from .pilot import METRICS
    from .build import build
else:
    from pilot import METRICS
    from build import build

N=80
PATHS=("cutA","cutB","B","A","AA","AB","ABB","ABA")
FORKS=PATHS[3:]
EPOCHS=15
WINDOW=1600
TRANSFER=2400
WH="seed host path epoch climate mode difference positive negative".split()+METRICS
CH="seed path id prior0 side0 steps0 edits0 copy0 prior1 side1 steps1 edits1 copy1".split()


def keys(i,pilot):
    if i not in range(4 if pilot else N):
        raise ValueError("outside the panel")
    return (1050000013+2111*i,1060000019+2179*i) if pilot else (2010000019+2111*i,2020000023+2179*i)


def orientation(a,b):
    if any(len(s)!=22 or set(s)-set("0123456") for s in (a,b)):
        raise ValueError("invalid physical copy")
    g=[int(u)+int(v)-6 for u,v in zip(a,b)]
    def sign(x):
        return (x>0)-(x<0)
    for i,j in ((0,1),(1,0)):
        current=sign(g[i])
        prior=sign(g[4+2*i+j])*sign(g[j])
        if g[2+i]>g[2+j] and current and current==-prior:
            return 1, current*sign(g[18+i]-g[8+i])
    return 0,0


def census(rows,seed,path,previous,last):
    bank={}
    carriers=positive=negative=0
    for _ in range(last["alive"]):
        row=next(rows,[])
        if len(row)!=len(CH)+1 or row[:3]!=["C",str(seed),path]:
            raise ValueError("missing chromosome record")
        uid=int(row[3])
        if uid<=0 or uid in bank:
            raise ValueError("invalid endpoint UID")
        for start in (4,9):
            prior,side,steps,edits=map(int,row[start:start+4])
            if prior not in previous or side not in (0,1) or steps<0 or edits<0 or edits>steps*22:
                raise ValueError("invalid tag")
            before=previous[prior][side]
            after=row[start+4]
            distance=sum(abs(int(x)-int(y)) for x,y in zip(before,after))
            if (distance>edits or (edits-distance)%2 or
                    (not steps and (uid!=prior or side!=(start-4)//5))):
                raise ValueError("impossible strand history")
        pair=row[8],row[13]
        diff,sgn=orientation(*pair)
        bank[uid]=pair
        carriers+=diff
        positive+=sgn>0
        negative+=sgn<0
    if (carriers,positive,negative)!=tuple(last[k] for k in ("difference","positive","negative")):
        raise ValueError("orientation mismatch")
    return bank


def read_window(row,key,path,i,c,mode,previous):
    if len(row)!=len(WH)+1 or row[:7]!=["W",*map(str,(*key,path,i,c,mode))]:
        raise ValueError("wrong schedule")
    x=dict(zip(WH[6:],map(int,row[7:])))
    live,ticks,births,decisions=x["alive"],x["ticks"],x["births"],x["decisions"]
    length=WINDOW if i else TRANSFER
    if (min(x.values())<0 or live>min(previous+births,512) or
            x["positive"]+x["negative"]>x["difference"] or x["difference"]>live or
            bool(previous)!=bool(ticks) or ticks>length or (live and ticks!=length) or
            not ticks<=decisions<=ticks*512 or decisions<births*2 or
            x["steady"]+x["changed"]!=decisions+live-previous-births or
            x["first"]!=x["breeders"] or x["breeders"]>births or
            x["mutations"]>(44*births if i else 0)):
        raise ValueError("invalid demographic or genetic count")
    if (not x["bad"]<=x["risky"]<=min(x["risk"],x["gathers"]) or
            max(x["risk"],x["gathers"])>decisions or x["good"]>x["gathers"]-x["risky"] or
            not x["good"]<=x["earned"]<=7*x["good"] or not x["bad"]<=x["lost"]<=7*x["bad"]):
        raise ValueError("invalid harvest")
    if (not x["visible"]==x["pairs"]<=x["checked"]<=decisions or
            sum(x[k] for k in ("up","down","both","neither"))!=x["pairs"] or
            sum(x[k] for k in ("prefer","avoid","stable","absent"))!=x["matched"] or
            not x["inexact"]<=x["coded"]<=x["matched"]<=x["checked"] or
            (path.startswith("cut") and any(x[k] for k in ("up","down","prefer","avoid","coded"))) or
            (mode=="same" and x["checked"]) or (mode!="same" and x["altered"]) or
            x["altered"]>decisions):
        raise ValueError("invalid paired probes")
    return x


def validate(key,raw):
    rows=iter(csv.reader(raw.splitlines()))
    data={}
    banks={"":dict.fromkeys(range(1,257),("3"*22,"3"*22))}
    for path in PATHS:
        previous=len(banks[path[:-1]]) if path in FORKS else 256
        for i in range(1,EPOCHS+1):
            last=read_window(next(rows,[]),key,path,i,path[-1],"live",previous)
            data[path,i]=last
            previous=last["alive"]
        if path not in FORKS:
            continue
        banks[path]=census(rows,key[0],path,banks[path[:-1]],last)
        for c in "AB":
            for mode in ("intact","same"):
                data[path,c,mode]=read_window(next(rows,[]),key,path,0,c,mode,256 if previous else 0)
    if next(rows,None) is not None:
        raise ValueError("unexpected trailing data")
    return data


def write(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(root,pilot,jobs,read):
    n=4 if pilot else N
    if not read:
        root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root.resolve()) as tmp:
            exe=build(Path(tmp),"experiment.cpp")
            def one(i):
                path=root/f"{i:03}.csv"
                key=keys(i,pilot)
                if path.exists():
                    validate(key,path.read_text())
                    return
                raw=subprocess.check_output([exe],input="%d %d\n"%key,text=True)
                validate(key,raw)
                staged=Path(tmp)/path.name
                staged.write_text(raw)
                staged.replace(path)
            begin=time.monotonic()
            with ThreadPoolExecutor(jobs) as pool:
                for i,_ in enumerate(pool.map(one,range(n))):
                    print(f"{i+1}/{n} validated in {time.monotonic()-begin:.1f}s",flush=True)
    data=[]
    for i in range(n):
        raw=(root/f"{i:03}.csv").read_text()
        data.append(validate(keys(i,pilot),raw))
    with (root/"windows.csv").open("w") as w,(root/"chromosomes.csv").open("w") as c:
        print(",".join(WH),file=w)
        print(",".join(CH),file=c)
        for i in range(n):
            for line in (root/f"{i:03}.csv").read_text().splitlines():
                print(line[2:],file=w if line.startswith("W,") else c)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--jobs",type=int,choices=(1,2),default=2)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--read",action="store_true")
    args=p.parse_args()
    data=run(args.root,args.pilot,args.jobs,args.read)
    from score import export
    export(args.root,data,args.pilot)
