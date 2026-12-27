"""Run, reduce and check the deliberately supplied history mechanism."""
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

require, ratio, write = run.require, a.ratio, a.write
SEEDS = run.SEEDS[:24]
ARMS = ("register","limited","muted")
CASES = [(s,arm) for s in SEEDS for arm in ARMS]
AUDIT = "kept same_site switches to_food to_rest other wins losses credit regret".split()
HEADER = [*run.HEADER[:4], *AUDIT, *run.HEADER[4:]]
TRACE = "seed arm lag eligible different favors avoids".split()


def schedule(arm, solo=False):
    return run.schedule("blank", solo or arm!="register")


def validate(case, rows, trace, solo=False):
    seed,arm = case
    require(arm in ARMS, "invalid expression")
    mimic = "six" if arm=="limited" else "blank"
    for r in rows:
        require(len(r)==len(HEADER) and r[1]==arm, "invalid register columns or arm")
    compact = [[r[0], mimic, *r[2:4], *r[4+len(AUDIT):]] for r in rows]
    data = run.validate((seed,mimic), compact, solo or arm!="register")
    for v,row in zip(data.values(), rows, strict=True):
        v.update(zip(AUDIT, map(int,row[4:4+len(AUDIT)]),strict=True))
        require(min(v.values())>=0 and not v["linked"] and v["kept"]<=v["point_changes"],
                "retained addresses")
        require(v["switches"]==v["to_food"]+v["to_rest"]+v["other"]<=v["same_site"]<=v["probes"]
                and v["switches"]<=v["different"] and v["wins"]+v["losses"]<=v["to_food"]+v["to_rest"]
                and v["wins"]<=v["credit"]<=8*v["wins"] and v["losses"]<=v["regret"]<=8*v["losses"],
                "same-site comparison")
        # Every nonempty circuit has width-1 edges. The number of
        # nonempty controllers is therefore power minus links.
        require(v["wide"]<=v["power"]-v["links"]<=v["active"] and
                (v["power"]-v["links"])*(12 if arm!="limited" else 6)>=v["power"],
                "invalid register topology")
        require(arm=="register" or not v["deep"] and not v["different"], "older signs leaked")
    final = data["source",24]
    require(len(trace)==12, "incomplete lag trace")
    ages = []
    for i,r in enumerate(trace,1):
        require(len(r)==len(TRACE) and r[:3]==[str(seed),arm,str(i)], "lag trace order")
        n,d,f,b = map(int,r[3:])
        require(min(n,d,f,b)>=0 and f+b<=d<=n<=final["active"] and
                (not ages or ages[-1]["eligible"]==n), "lag support")
        require(not d or (i<=final["oldest"] and (i<=6 or
                (arm=="register" and d<=final["deep"]))), "lag outside reach")
        ages.append(dict(eligible=n,different=d,favors=f,avoids=b,response=ratio(f-b,n)))
    return data,ages


def build(path):
    exe = path/"register"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                    "-O3", HERE/"register.cpp", "-o", exe],check=True)
    return exe


def execute(exe, case, solo=False):
    seed,arm = case
    p = subprocess.run([exe], input=f"{seed} {arm} {int(solo)}\n", text=True,capture_output=True)
    if p.returncode:
        raise RuntimeError(f"register failed for {case}: {p.stderr[-800:]}")
    rows = list(csv.reader(p.stdout.splitlines()))
    trace = list(csv.reader(p.stderr.splitlines()))
    validate(case, rows, trace, solo)
    return rows,trace


def panel(path, jobs, cases=CASES, solo=False):
    t = time.monotonic()
    path.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = build(Path(work))
        with (path/"panel.csv").open("x", newline="") as out, (path/"ages.csv").open("x",newline="") as log:
            w = csv.writer(out,lineterminator="\n")
            lags = csv.writer(log,lineterminator="\n")
            w.writerow(HEADER)
            lags.writerow(TRACE)
            for i,(rows,trace) in enumerate(pool.map(lambda key:execute(exe,key,solo), cases),1):
                w.writerows(rows)
                lags.writerows(trace)
                out.flush()
                log.flush()
                if not i%3 or i==len(cases):
                    print(f"{i}/{len(cases)} in {time.monotonic()-t:.1f}s",flush=True)


def read(path, cases=CASES, solo=False):
    data,ages = {},{}
    with (path/"panel.csv").open(newline="") as src, (path/"ages.csv").open(newline="") as log:
        reader, trace = csv.reader(src),csv.reader(log)
        require(next(reader,None)==HEADER and next(trace,None)==TRACE, "header")
        for key in cases:
            rows = [next(reader,[]) for _ in schedule(key[1],solo)]
            later = [next(trace,[]) for _ in range(12)]
            require(key not in data, "duplicate case")
            data[key],ages[key] = validate(key,rows,later,solo)
        require(next(reader,None) is None and next(trace,None) is None, "trailing entries")
    return data,ages


def source(t):
    r = a.source(t)
    old = t["source",24]
    r.update(long=ratio(old["wide"],old["active"]), silent_long=ratio(old["silent"],2*old["active"]))
    r["kept"] = sum(t["source",i]["kept"] for i in range(1,25))
    for k in AUDIT[1:]:
        r[k] = sum(t["source",i][k] for i in range(22,25))
    r["payoff"] = ratio(r["credit"]-r["regret"],r["same_site"])
    r["nothing"] = 0
    return r


def contrasts(values):
    comparisons = [("hard",arm,"hard") for arm in ("limited","muted","blank","move")]
    comparisons.extend(("hard","register",k) for k in ("repeat","zero","target"))
    comparisons.extend((k,"register","target") for k in ("recent","older"))
    comparisons.extend([("long","register","silent_long"),("long","muted","long"),
                        ("response","register","nothing"),("payoff","register","nothing")])
    for x,arm,y in comparisons:
        paired = [(values[s,"register"][x],values[s,arm][y]) for s in SEEDS]
        counts = a.exact([p-q for p,q in paired])
        counts["adjusted"] = min(1,len(comparisons)*counts["p"])
        yield dict(arm="register", first=x, other=arm, second=y,
                   mean_first=mean(p for p,q in paired), mean_second=mean(q for p,q in paired),
                   **counts)


def compare(values):
    for arm in ARMS:
        group = [values[s,arm] for s in SEEDS]
        row = dict(arm=arm,origins=len(group),living=sum(r["present"]>0 for r in group),
                   with_width=sum(r["wide"]>0 for r in group),
                   with_depth=sum(r["deep_n"]>0 for r in group),
                   with_probes=sum(r["probes"]>0 for r in group),
                   with_same_site=sum(r["same_site"]>0 for r in group),
                   positive=sum(r["response"]>0 for r in group),
                   negative=sum(r["response"]<0 for r in group),
                   profit=sum(r["payoff"]>0 for r in group),
                   harm=sum(r["payoff"]<0 for r in group))
        for k in group[0]:
            if k=="nothing":
                continue
            if group[0][k] is None:
                row[k] = None
                continue
            reducer = (mean if k in ("width","silent","depth","response","long","silent_long","payoff")
                       or k.endswith("_ticks") else max if k in ("largest","oldest") else sum)
            row[k] = reducer(r[k] for r in group)
        yield row


def lags(ages):
    for arm in ARMS:
        for i in range(12):
            group = [ages[s,arm][i] for s in SEEDS]
            yield dict(arm=arm,lag=i+1,origins=len(group),support=sum(r["eligible"]>0 for r in group),
                       reacting=sum(r["different"]>0 for r in group),
                       positive=sum(r["response"]>0 for r in group),
                       negative=sum(r["response"]<0 for r in group),
                       response=mean(r["response"] for r in group),
                       **{k:sum(r[k] for r in group) for k in TRACE[3:]})


def analyze(root,out):
    data,ages = read(root/"register")
    values = {k:source(t) for k,t in data.items()}
    for key,t in a.read(root/"panel.csv").items():
        if key[0] in SEEDS and key[1] in ("blank","move"):
            values[key] = a.source(t)
    out.mkdir(parents=True)
    write(out/"origins.csv",(dict(seed=s,arm=arm,**values[s,arm]) for s,arm in CASES))
    write(out/"effects.csv",contrasts(values))
    write(out/"summary.csv",compare(values))
    write(out/"lags.csv",lags(ages))


def verify(root):
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)/"recomputed"
        analyze(root,out)
        require(a.manifest(out)==a.manifest(root/"register"/"res"), "changed register tables")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--jobs",type=int,default=2,choices=range(1,17))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--one",type=int,choices=range(len(SEEDS)),metavar="INDEX")
    group.add_argument("--part",type=int,nargs=2,metavar=("START","STOP"))
    group.add_argument("--check",action="store_true")
    group.add_argument("--analyze",action="store_true")
    args = cli.parse_args()
    if args.check:
        verify(args.root)
    elif args.analyze:
        analyze(args.root,args.root/"register"/"res")
    elif args.one is not None:
        panel(args.root/"register",1,[(SEEDS[args.one],"register")],True)
    else:
        start,stop = args.part or (0,len(SEEDS))
        if not 0<=start<stop<=len(SEEDS):
            cli.error("invalid range")
        panel(args.root/"register",args.jobs,CASES[start*3:stop*3])
