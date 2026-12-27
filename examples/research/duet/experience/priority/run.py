"""Generate and validate lottery and reverse priority histories in the host study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.priority.build import compile_world
from examples.research.duet.experience.gate import run as gate
from examples.research.duet.experience.gate.run import SEEDS, SPEC, a

RULES=("native","lottery","reverse")
FIELDS="mode excess_ticks binding scarce replaced native_age age seats".split()
CASES=list(product(SEEDS,(40,60),(1,2)))
HEADER=FIELDS+gate.HEADER


def baseline(seed,threshold):
    return seed,threshold,threshold,512,4


def validate(key,rows):
    seed,h,mode=key
    a.require(len(rows)==len(SPEC) and all(len(r)==len(HEADER) for r in rows),"priority row count or width")
    table=gate.validate(baseline(seed,h),[r[len(FIELDS):] for r in rows])
    for slot,raw in zip(SPEC,rows,strict=True):
        t=table[slot]
        m,x,k,n,d,y,z,b=map(int,raw[:len(FIELDS)])
        denied=t["winners"]-b
        a.require(m==mode and m in (1,2) and b==t["births"],"priority identity or delivered")
        a.require(0<=k<=x<=min(t["ticks"],denied,t["full"]) and x<=denied<=256*x
                  and k<=n<=min(b,255*k) and 0<=d<=min(n,denied) and
                  (m!=2 or slot[0]!="source" or d>=k),"allocation changes")
        a.require(b<=y<=511*b and b<=z<=511*b and abs(y-z)<=510*d
                  and (slot[0]=="source" or d==0),"age or changed future")
        t.update(zip(FIELDS,map(int,raw[:len(FIELDS)]),strict=True))
    return table


def read(path):
    out={}
    with path.open(newline="") as src:
        reader=csv.reader(src)
        a.require(next(reader,None)==HEADER,"wrong priority header")
        for key in CASES:
            out[key]=validate(key,[next(reader,[]) for _ in SPEC])
        a.require(next(reader,None) is None,"trailing priority data")
    return out


def simulate(exe,key):
    s,h,m=key
    request=f"{s} {h} {h} 512 4 {m+1}\n".encode()
    p=subprocess.run([exe],input=request,capture_output=True)
    if p.returncode:
        raise RuntimeError(f"{key}: {p.stderr[-500:]}")
    validate(key,list(csv.reader(p.stdout.decode().splitlines())))
    return p.stdout


def run_cases(path,jobs=3,*,controls=False,exe=None):
    if jobs<=0:
        raise ValueError("need a positive number of workers")
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        if exe is None:
            exe=compile_world(Path(work))
        if controls:
            a.write(path,[gate.control(exe,h,False) for h in (40,60)])
            return
        with path.open("xb") as out:
            out.write((",".join(HEADER)+"\n").encode())
            for i,raw in enumerate(pool.map(lambda key:simulate(exe,key),CASES),1):
                out.write(raw)
                out.flush()
                if i%4==0:
                    print(f"{i}/{len(CASES)} in {time.monotonic()-start:.1f}s",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--controls",action="store_true")
    args=cli.parse_args()
    run_cases(args.out,args.jobs,controls=args.controls)
