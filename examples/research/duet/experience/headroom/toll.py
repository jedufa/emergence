"""Stress previously free controllers by introducing personal charges at high risk."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.headroom import analyze as a, run

require = run.require
COST = "assessed exposure billed actual audited audited_paid".split()
HEADER = [*run.HEADER[:4],*COST,*run.HEADER[4:]]
PHASES = ("paid","target","hard")
SPEC = run.schedule("move",True)[:24]+[(name,i) for name in PHASES for i in range(1,5)]


def validate(seed, rows, baseline):
    require(all(len(r)==len(HEADER) for r in rows),"cost columns")
    data = run.validate((seed,"move"),[r[:4]+r[4+len(COST):] for r in rows],spec=SPEC)
    for ((name,i),v),r in zip(data.items(),rows,strict=True):
        counts = dict(zip(COST,map(int,r[4:4+len(COST)]),strict=True))
        if name in ("source","hard"):
            require(v==baseline[name,i],"free replay mismatch")
            require(not any(counts.values()),"unexpected charge")
        else:
            n,x,b,c,q,p = counts.values()
            require(min(counts.values())>=0 and n==v["decisions"] and b==c<=n and
                    b<=x<=12*n and p<=c and p<=q<=n and q-p<=n-c and
                    (name!="paid" or q==v["checks"]),"personal cost accounting")
        v.update(counts)
    return data


def panel(root,jobs):
    root.mkdir()
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = Path(work)/"toll"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                        "-O3", HERE/"toll.cpp", "-o", exe],check=True)

        def execute(seed):
            p = subprocess.run([exe],input=f"{seed}\n",capture_output=True,text=True)
            if p.returncode or p.stderr:
                raise RuntimeError(f"toll failed {seed}: {p.stderr[-800:]}")
            rows = list(csv.reader(p.stdout.splitlines()))
            require(len(rows)==36 and all(len(r)==len(HEADER) for r in rows),"incomplete toll simulation")
            return rows

        with (root/"panel.csv").open("x",newline="") as out:
            w = csv.writer(out,lineterminator="\n")
            w.writerow(HEADER)
            for i,rows in enumerate(pool.map(execute,run.SEEDS),1):
                w.writerows(rows)
                out.flush()
                if not i%4:
                    print(f"{i}/{len(run.SEEDS)} in {time.monotonic()-start:.1f}s",flush=True)


def read(root):
    baseline = a.read(root.parent/"panel.csv")
    data = {}
    with (root/"panel.csv").open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==HEADER,"toll header")
        for s in run.SEEDS:
            rows = [next(reader,[]) for _ in SPEC]
            data[s] = validate(s,rows,baseline[s,"move"])
        require(next(reader,None) is None,"trailing data")
    return data


def origin(seed,t):
    row = dict(seed=seed)
    for phase in PHASES:
        row[phase] = int(t[phase,4]["active"]>0)
        row[phase+"_end"] = t[phase,4]["active"]
        for k in ("ticks","births","decisions","altered",*COST):
            row[phase+"_"+k] = sum(t[phase,i][k] for i in range(1,5))
        row[phase+"_fee"] = a.ratio(row[phase+"_actual"],row[phase+"_decisions"])
    return row


def summary(rows):
    for phase in PHASES:
        alive = [r for r in rows if r[phase]]
        losses = [r[phase+"_ticks"] for r in rows if not r[phase]]
        total = dict(phase=phase,origins=len(rows),survival=len(alive),
                     both=sum(r["hard"] for r in alive),
                     free_only=sum(r["hard"] and not r[phase] for r in rows),
                     new=sum(not r["hard"] for r in alive),
                     neither=sum(not r["hard"] and not r[phase] for r in rows),
                     duration=mean(r[phase+"_ticks"] for r in rows),
                     median_loss=median(losses) if losses else None,
                     minimum_loss=min(losses,default=None), maximum_loss=max(losses,default=None))
        for k in ("births","decisions","altered",*COST):
            total[k] = sum(r[phase+"_"+k] for r in rows)
        total.update(pooled_fee=a.ratio(total["actual"],total["decisions"]),
                     pooled_expected=a.ratio(total["exposure"],128*total["decisions"]),
                     mean_fee=mean(r[phase+"_fee"] for r in rows))
        yield total


def effect(rows):
    counts = a.exact([r["paid"]-r["target"] for r in rows])
    counts.pop("adjusted")  # One follow-up test.
    return dict(first="paid",second="target",**counts)


def analyze(root,out):
    data = read(root)
    rows = [origin(s,t) for s,t in data.items()]
    out.mkdir(parents=True)
    a.write(out/"origins.csv",rows)
    a.write(out/"summary.csv",summary(rows))
    a.write(out/"effects.csv",[effect(rows)])


def verify(root):
    root = Path(root)
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)/"recomputed"
        analyze(root,out)
        require(a.manifest(out)==a.manifest(root/"res"),"changed cost results")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="toll directory beside the primary panel.csv")
    cli.add_argument("--jobs",type=int,default=2,choices=range(1,17))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check",action="store_true")
    group.add_argument("--analyze",action="store_true")
    args = cli.parse_args()
    if not args.check:
        if not args.analyze:
            panel(args.root,args.jobs)
        analyze(args.root,args.root/"res")
    verify(args.root)
