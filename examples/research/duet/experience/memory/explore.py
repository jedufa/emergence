"""Development only. Explore the information retained between ticks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile
from typing import NamedTuple

FLAGS = ["g++","-std=c++20","-O3","-fno-strict-aliasing"]
P = Path(__file__).parent
OBS = ("alive births breeders mutations ticks decisions risk gathers risky good bad earned lost "
       "first checked pairs visible up down both neither steady changed altered").split()
STAGES = list("123456")+["own","cut","repeat","blind"]


class Setup(NamedTuple):
    units:int = 3
    bound:int = 127
    offset:int = 32
    bias:int = 1
    readout:int = 1
    scale:int = 1
    wide:int = 3
    training:int = 224
    challenge:int = 384
    period:int = 8
    mu:int = 8
    gain:int = 96
    steps:int = 2400
    cut:int = 32


HEADER = ["seed","host",*Setup._fields,"stage",*OBS]


def dev(i):
    if i not in range(4):
        raise ValueError("outside development")
    return 1050000013+2111*i,1060000019+2179*i


def base():
    for bound in (1,7,31,127,1023):
        for bias in (1,0):
            yield Setup(bound=bound,bias=bias)
    for bound in (31,127,1023):
        for wide in (1,2):
            yield Setup(bound=bound,wide=wide)
    for readout in (3,15,127):
        for bias in (1,0):
            yield Setup(readout=readout,bias=bias)
    for scale in (2,4,8):
        for bound in (7,31,127):
            yield Setup(scale=scale,bound=bound)


def validate_counts(x,limit,mutate,audit,cut=False):
    if (min(x.values())<0 or x["alive"]>512 or x["ticks"]>limit or
            (x["alive"] and x["ticks"]!=limit) or x["decisions"]>512*x["ticks"]
            or x["ticks"]>x["decisions"] or x["first"]!=x["breeders"]
            or x["breeders"]>x["births"] or 2*x["births"]>x["decisions"]
            or (not mutate and x["mutations"])):
        raise ValueError("invalid demographic counter")
    if (not x["bad"]<=x["risky"]<=min(x["gathers"],x["risk"]) or
            x["good"]>x["gathers"]-x["risky"] or x["risk"]>x["decisions"] or
            x["gathers"]-x["risky"]>x["decisions"]-x["risk"] or
            not x["good"]<=x["earned"]<=7*x["good"] or
            not x["bad"]<=x["lost"]<=7*x["bad"] or
            x["steady"]+x["changed"]>x["decisions"] or x["altered"]>x["decisions"]):
        raise ValueError("invalid harvest or activity")
    if (not x["up"]+x["down"]<=x["visible"]<=x["pairs"]<=x["checked"]<=x["decisions"]
            or x["pairs"]!=sum(x[k] for k in ("up","down","both","neither"))
            or (not audit and x["checked"]) or (audit and x["alive"] and not x["checked"])
            or (cut and x["up"]+x["down"])):
        raise ValueError("invalid decision probe")


def validate(key,rows):
    if len(rows)!=len(STAGES):
        raise ValueError("missing stage")
    for j,(k,r) in enumerate(zip(STAGES,rows)):
        if len(r)!=len(HEADER) or r[:-len(OBS)]!=list(map(str,(*key,k))):
            raise ValueError("unexpected identity")
        x=dict(zip(OBS,map(int,r[-len(OBS):])))
        validate_counts(x,key[-2] if j<6 else 3600,j<6,k=="own")
        if 0<j<6 and rows[j-1][-len(OBS)]=="0" and any(x.values()):
            raise ValueError("restarted extinct source")
    return rows


def run(output,jobs,cases,source=P/"screen.cpp",header=HEADER,check=validate,flags=()):
    cases=list(cases)
    if not cases or len(set(cases))!=len(cases):
        raise ValueError("empty or duplicated cases")
    with tempfile.TemporaryDirectory() as tmp:
        def path(n):
            return Path(tmp)/str(n)
        for n in sorted({k[2] for k in cases}):
            subprocess.run(FLAGS+list(flags)+[f"-DDUET_UNITS={n}",source,"-o",path(n)],check=True)
        def one(key):
            pin=(*key[:2],*key[3:])
            raw=subprocess.check_output([path(key[2])],input=" ".join(map(str,pin))+"\n",text=True)
            return check(key,list(csv.reader(raw.splitlines())))
        with output.open("x",newline="") as f,ThreadPoolExecutor(jobs) as pool:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(header)
            for batch in pool.map(one,cases):
                w.writerows(batch)
                f.flush()


def cases(grid):
    for setup in grid:
        for i in range(4):
            yield *dev(i),*setup


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    run(args.output,args.jobs,cases(base()))
