"""Check post-challenge dependence without further mutational input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.headroom import analyze as a, run

require = run.require
HEADER = [*run.HEADER[:4],"native_changes","checked_copies",*run.HEADER[4:]]
PHASES = ("fixed","target","hard")
SPEC = run.schedule("move",True)[:24]+[(name,i) for name in PHASES for i in range(1,5)]


def validate(seed, rows, baseline):
    require(all(len(r)==len(HEADER) for r in rows), "withdrawal columns")
    data = run.validate((seed,"move"), [r[:4]+r[6:] for r in rows],spec=SPEC)
    for ((name,i),v),r in zip(data.items(),rows,strict=True):
        changes,checked = map(int,r[4:6])
        if name in ("source","hard"):
            require(v==baseline[name,i],"mutation-on replay mismatch")
            require(not checked and changes>=0 and (v["births"] or not changes), "native counter")
        else:
            require(not changes and checked==2*v["births"] and not v["proposals"] and
                    not v["up_attempts"] and not v["down_attempts"], "mutation during withdrawal")
        v.update(native_changes=changes,checked_copies=checked)
    return data


def execute(exe, seed, baseline):
    p = subprocess.run([exe],input=f"{seed}\n",capture_output=True,text=True)
    if p.returncode or p.stderr:
        raise RuntimeError(f"withdrawal failure {seed}: {p.stderr[-800:]}")
    rows = list(csv.reader(p.stdout.splitlines()))
    validate(seed,rows,baseline[seed,"move"])
    return rows


def panel(root,jobs):
    baseline = a.read(root/"panel.csv")
    path = root/"frozen"
    path.mkdir()
    t = time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = Path(work)/"frozen"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                        "-O3", HERE/"frozen.cpp", "-o", exe],check=True)
        with (path/"panel.csv").open("x",newline="") as out:
            w = csv.writer(out,lineterminator="\n")
            w.writerow(HEADER)
            for i,rows in enumerate(pool.map(lambda s:execute(exe,s,baseline),run.SEEDS),1):
                w.writerows(rows)
                out.flush()
                if not i%3:
                    print(f"{i}/{len(run.SEEDS)} in {time.monotonic()-t:.1f}s",flush=True)


def read(root):
    baseline = a.read(root/"panel.csv")
    data = {}
    with (root/"frozen"/"panel.csv").open(newline="") as f:
        reader = csv.reader(f)
        require(next(reader,None)==HEADER,"withdrawal header")
        for s in run.SEEDS:
            rows = [next(reader,[]) for _ in SPEC]
            data[s] = validate(s,rows,baseline[s,"move"])
        require(next(reader,None) is None,"trailing data")
    return data


def origin(seed,t):
    row = dict(seed=seed,response=a.source(t)["response"])
    for phase in PHASES:
        row[phase] = int(t[phase,4]["active"]>0)
        row[phase+"_end"] = t[phase,4]["active"]
        for k in ("ticks","births","native_changes","checked_copies","proposals","point_changes",
                  "additions","deletions","moved","altered"):
            row[phase+"_"+k] = sum(t[phase,i][k] for i in range(1,5))
    return row


def summary(rows):
    for phase in PHASES:
        subset = [r for r in rows if r[phase]]
        total = dict(phase=phase,origins=len(rows),survival=len(subset),
                     also_hard=sum(r["hard"] for r in subset),
                     hard_only=sum(r["hard"] and not r[phase] for r in rows),
                     new=sum(not r["hard"] for r in subset),
                     neither=sum(not r["hard"] and not r[phase] for r in rows),
                     duration=mean(r[phase+"_ticks"] for r in rows))
        for k in ("births","native_changes","checked_copies","proposals","point_changes",
                  "additions","deletions","moved","altered"):
            total[k] = sum(r[phase+"_"+k] for r in rows)
        yield total


def effect(rows):
    counts = a.exact([r["fixed"]-r["target"] for r in rows])
    counts.pop("adjusted")  # One follow-up test.
    return dict(first="fixed",second="target",**counts)


def analyze(root,out):
    data = read(root)
    rows = [origin(s,t) for s,t in data.items()]
    out.mkdir(parents=True)
    a.write(out/"origins.csv",rows)
    a.write(out/"summary.csv",summary(rows))
    a.write(out/"effects.csv",[effect(rows)])


def verify(root):
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)/"recomputed"
        analyze(root,out)
        require(a.manifest(out)==a.manifest(root/"frozen"/"res"),"changed withdrawal results")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--jobs",type=int,default=2,choices=range(1,17))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check",action="store_true")
    group.add_argument("--analyze",action="store_true")
    args = cli.parse_args()
    if not args.check:
        if not args.analyze:
            panel(args.root,args.jobs)
        analyze(args.root,args.root/"frozen"/"res")
    verify(args.root)
