"""Simulate matched policy placement, with no supplied response and no clock signal."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.upkeep import analyze as a

KEYS = [4010000009+11939*i for i in range(512)]
ARMS = ("near","split")
HEADER = ["neighbors","first_grand","grand","two","risk_level"]+a.HEADER


def stages(name,route="panel"):
    groups = [("source",24)]
    if route=="panel":
        groups += [("short",4)]
    if route!="gradual":
        groups += [("hard",4)]
    if name=="near" and route!="direct":
        if route=="panel":
            groups += [("wait",6),("flat",4)]
        groups += [("rise",6)]
        if route=="panel":
            groups += [("blind",4)]
        groups += [("gradual",4)]
    return [(g,i+1) for g,n in groups for i in range(n)]


def build(path):
    exe=path/"world"
    subprocess.run(["g++","-std=c++20","-O3","-DDUET_UNITS=2","-fno-strict-aliasing",
                    HERE/"world.cpp","-o",exe],check=True)
    return exe


def run(path, jobs, one=None, route="direct"):
    start=time.monotonic()
    keys = [(s,n,"panel") for s in KEYS for n in ARMS] if one is None else [(KEYS[one],"near",route)]
    with tempfile.TemporaryDirectory() as work:
        exe=build(Path(work))

        def episode(case):
            seed,name,mode=case
            raw=subprocess.check_output([exe],text=True,input=f"{seed} {name} {mode}\n")
            rows=list(csv.reader(raw.splitlines()))
            spec=stages(name,mode)
            a.require(len(rows)==len(spec),"missing window")
            for r,(phase,part) in zip(rows,spec):
                a.require(len(r)==len(HEADER) and r[5:9]==[str(seed),name,phase,str(part)],"window keys")
            return rows

        with path.open("x",newline="") as out, ThreadPoolExecutor(jobs) as pool:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(HEADER)
            for i,rows in enumerate(pool.map(episode,keys),1):
                writer.writerows(rows)
                out.flush()
                if not i%16 or i==len(keys):
                    print(f"{i}/{len(keys)} in {time.monotonic()-start:.1f}s",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--jobs",type=int,default=2,choices=range(1,17))
    cli.add_argument("--one",type=int,choices=range(len(KEYS)),metavar="INDEX")
    cli.add_argument("--route",choices=("direct","gradual"),default="direct")
    args=cli.parse_args()
    run(args.output,args.jobs,args.one,args.route)
