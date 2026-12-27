"""Check the per-origin observations and reproduce every planned comparison."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.headroom.from_birth import run
from examples.research.duet.experience.upkeep.analyze import ratio, exact, write

require = run.require
TOTAL = "ticks decisions births assessed exposure actual checks altered proposals applied point_changes additions deletions linked moved".split()
END = "active power wide deep largest oldest".split()
BEHAVIOR = "probes different favors avoids".split()
KEYS = ["lag", "seed", "arm", "phase", "digest", *TOTAL, *END, *BEHAVIOR]
FORKS = ("recent", "target", "older")


def validate(lag, key, rows):
    seed, arm = key
    cap = 6 if arm=="six" else 12
    data = {}
    spec = run.schedule(arm)
    require(arm in run.ARMS and lag in (5,7) and len(rows)==len(spec), "case or length")
    for (phase,i), row in zip(spec, rows, strict=True):
        require(row[:5]==[str(lag),str(seed),arm,phase,str(i)] and len(row)==len(run.HEADER),
                "identity or schedule")
        v = dict(zip(run.HEADER[5:], map(int,row[5:]), strict=True))
        source = phase=="source"
        prev = data.get((phase,i-1)) if source or i>1 else data["source",24]
        n = prev["active"] if prev else 256
        start = prev["start"]+prev["ticks"] if prev else 0
        limit = 2400 if source else 3600
        t,d,b,a = (v[k] for k in ("ticks","decisions","births","active"))
        require(min(v.values())>=0 and v["start"]==start and bool(t)==bool(n) and
                t<=limit and (not a or t==limit) and t<=d<=512*t and a<=min(n+b,512) and
                v["breeders"]<=b<=d//2 and v["good"]+v["bad"]<=v["gathers"]<=d and
                v["risk"]<=d and (t or not any(x for k,x in v.items() if k!="start")), "time or census")
        require(v["deep"]<=v["wide"]<=a and lag*v["wide"]<=v["power"]<=cap*a and
                v["power"]<=v["copied"]<=2*v["power"] and v["oldest"]<=v["largest"]<=cap and
                v["max_birth"]<=cap and v["silent"]<=2*a and
                lag*v["silent"]<=v["silent_power"]<=2*cap*a and
                bool(v["wide"])==(v["largest"]>=lag) and bool(v["deep"])==(v["oldest"]>=lag),
                "width or depth")
        require(v["point_changes"]<=v["applied"]<=v["proposals"]<=2*b and
                v["moved"]<=v["linked"]<=v["additions"]<=v["up_attempts"] and
                v["deletions"]<=v["down_attempts"] and v["up_attempts"]+v["down_attempts"]<=2*b and
                (arm!="blank" or not v["linked"]) and
                v["moved"]==(v["linked"] if arm in ("move","six","late") else 0), "mutations")
        require(v["probes"]==v["favors"]+v["avoids"]+v["same"] and
                v["favors"]+v["avoids"]<=v["different"]<=v["probes"]-v["weak"] and
                v["probes"]<=v["checks"]<=d and v["altered"]<=d and
                (cap>=lag or v["weak"]==v["probes"]) and
                (not v["checks"] if phase in FORKS else not v["altered"]), "decision count")
        paid = not (source and arm=="late")
        require(v["assessed"]==int(paid)*d and v["actual"]==v["billed"]<=v["assessed"] and
                v["actual"]<=v["exposure"]<=cap*v["assessed"], "personal fee")
        data[phase,i] = v
    return data


def reduce_case(lag, key, path):
    with path.open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==run.HEADER,"raw header")
        data = validate(lag,key,list(reader))
    digest = sha256(path.read_bytes()).hexdigest()
    for phase in dict.fromkeys(p for p,i in data):
        windows = [v for (p,i),v in data.items() if p==phase]
        observed = windows[-3:] if phase=="source" else windows
        yield dict(lag=lag,seed=key[0],arm=key[1],phase=phase,digest=digest if phase=="source" else "",
                   **{k:sum(v[k] for v in windows) for k in TOTAL},
                   **{k:windows[-1][k] for k in END},
                   **{k:sum(v[k] for v in observed) for k in BEHAVIOR})


def read(lag, path, seeds):
    data = {}
    with path.open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==KEYS,"origin header")
        for s in seeds:
            for a in run.ARMS:
                cap = 6 if a=="six" else 12
                for p in dict.fromkeys(name for name,i in run.schedule(a)):
                    row = next(reader,[])
                    require(len(row)==len(KEYS) and row[:4]==[str(lag),str(s),a,p],"origin order")
                    source = p=="source"
                    require(len(row[4])==(64 if source else 0) and
                            all(c in "0123456789abcdef" for c in row[4]),"digest")
                    v = dict(zip(KEYS[5:],map(int,row[5:]),strict=True))
                    t,d,b,n = (v[k] for k in ("ticks","decisions","births","active"))
                    limit = 57600 if source else 14400
                    paid = not (source and a=="late")
                    require(min(v.values())>=0 and t<=limit and (not n or t==limit) and
                            t<=d<=512*t and b<=d//2 and n<=512 and
                            bool(t)==(source or bool(data[s,a,"source"]["active"])), "duration")
                    require(v["assessed"]==int(paid)*d and v["actual"]<=v["assessed"] and
                            v["actual"]<=v["exposure"]<=cap*v["assessed"], "fee")
                    require(v["deep"]<=v["wide"]<=n and lag*v["wide"]<=v["power"]<=cap*n and
                            v["oldest"]<=v["largest"]<=cap and bool(v["deep"])==(v["oldest"]>=lag) and
                            bool(v["wide"])==(v["largest"]>=lag), "depth")
                    require(v["favors"]+v["avoids"]<=v["different"]<=v["probes"]<=v["checks"]<=d
                            and (cap>=lag or not v["different"]) and v["altered"]<=d and
                            (not v["checks"] if p in FORKS else not v["altered"]), "behavior")
                    v.update(width=ratio(v["power"],n), depth=ratio(v["deep"],n),
                             response=ratio(v["favors"]-v["avoids"],v["probes"]),alive=int(n>0))
                    data[s,a,p] = v
        require(next(reader,None) is None,"trailing data")
    return data


def summary(data, seeds):
    for a in run.ARMS:
        for p in dict.fromkeys(name for name,i in run.schedule(a)):
            rows = [data[s,a,p] for s in seeds]
            yield dict(arm=a,phase=p,origins=len(rows),alive=sum(r["alive"] for r in rows),
                       with_depth=sum(r["deep"]>0 for r in rows),
                       positive=sum(r["response"]>0 for r in rows),
                       negative=sum(r["response"]<0 for r in rows),
                       mean_ticks=mean(r["ticks"] for r in rows),
                       width=mean(r["width"] for r in rows),depth=mean(r["depth"] for r in rows),
                       response=mean(r["response"] for r in rows) if p not in FORKS else "",
                       **{k:sum(r[k] for r in rows) for k in TOTAL+BEHAVIOR})


def contrasts(data, seeds):
    tests = [("move","hard",a,"hard","alive") for a in ("blank","link","six")]
    tests += [("late","hard","move","hard","alive")]
    tests += [("move",p,"move","target","alive") for p in ("hard","recent","older")]
    tests += [("move","source","blank","source","response")]
    for a,p,b,q,metric in tests:
        r = exact([data[s,a,p][metric]-data[s,b,q][metric] for s in seeds])
        r["adjusted"] = min(1,len(tests)*r["p"])
        yield dict(first=a,phase=p,other=b,comparison=q,metric=metric,**r,
                   passed=int(r["wins"]>r["losses"] and r["adjusted"]<.05))


def analyze(lag, directory, raw=None, check=False, seeds=run.SEEDS):
    require(lag in (5,7) and seeds and (lag==5 or seeds==run.SEEDS),"incomplete primary")
    if not check:
        directory.mkdir()
    with tempfile.TemporaryDirectory() as work:
        out = Path(work) if check else directory
        origins = directory/"origins.csv"
        if raw:
            paths = {(s,a):raw/f"{s}_{a}.csv" for s in seeds for a in run.ARMS}
            require(set(raw.glob("*.csv"))==set(paths.values()),"unexpected or missing files")
            write(out/"origins.csv",(r for key,path in paths.items() for r in reduce_case(lag,key,path)))
            require((out/"origins.csv").read_bytes()==origins.read_bytes(),"different raw data")
        data = read(lag,origins,seeds)
        write(out/"summary.csv",summary(data,seeds))
        if lag==7:
            write(out/"contrasts.csv",contrasts(data,seeds))
        if check:
            for path in out.iterdir():
                require(path.read_bytes()==(directory/path.name).read_bytes(),"changed "+path.name)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--lag",type=int,choices=[5,7],default=7)
    cli.add_argument("--count",type=int,choices=range(1,25),default=24)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    if not args.check and not args.raw:
        cli.error("generation requires --raw")
    analyze(args.lag,args.directory,args.raw,args.check,run.SEEDS[:args.count])
