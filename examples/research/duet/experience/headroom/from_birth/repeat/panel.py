"""Repeat the paid seven-step comparison without changing the engine or endpoints."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.headroom.from_birth import run, analyze as a
from examples.research.duet.experience.origin_link.trace import require

SEEDS=[3840000053+19373*i for i in range(128)]
ARMS=("move","six")
CASES=[(s,m) for s in SEEDS for m in ARMS]
CONTROLS=[(s,m) for s in SEEDS[::32] for m in ARMS]


def check_keys(archive=None):
    seen=set(run.SEEDS)
    if archive:
        manifest=json.loads((HERE.parents[2]/"OPPORTUNITY_MEASUREMENTS.json").read_text())
        for entry in manifest["counts"]["panels"]:
            name=entry["panel"]
            if not name.endswith(".csv"):
                name+="/panel.csv"
            path=archive/name
            require(sha256(path.read_bytes()).hexdigest()==manifest["sha256"][name],"archive "+name)
            with path.open(newline="") as src:
                seen.update(int(x["seed"]) for x in csv.DictReader(src) if x["phase"] in ("source","hard"))
    for path in HERE.parents[2].rglob("*.csv"):
        if HERE in path.parents:
            continue
        with path.open(newline="") as src:
            rows=csv.reader(src)
            cols=[i for i,k in enumerate(next(rows,[])) if k in ("seed","field","next","origin")]
            if cols:
                for x in rows:
                    seen.update(int(x[i]) for i in cols if i<len(x) and x[i].isdigit())
    seen.update(3860000059+9791*i for i in range(1024))
    require(len(set(SEEDS))==128 and not set(SEEDS)&seen,"seed collision")
    print("Different from",len(seen),"recorded keys and identifiers",flush=True)


def simulate(root,jobs):
    root.mkdir()
    run.panel(root/"main",jobs,7,CASES)
    run.panel(root/"alternate",min(2,jobs),7,CONTROLS,True)


def contrast(data,seeds):
    comparisons=[("hard","six","hard"),("hard","move","target"),
                 ("recent","move","target"),("older","move","target")]
    for phase,other,comparison in comparisons:
        paired=[(data[s,"move",phase]["alive"],data[s,other,comparison]["alive"]) for s in seeds]
        v=a.exact([x-y for x,y in paired])
        v["adjusted"]=min(1,4*v["p"])
        yield dict(first="move",phase=phase,other=other,comparison=comparison,
                   both=paired.count((1,1)),neither=paired.count((0,0)),**v,
                   passed=int(v["wins"]>v["losses"] and v["adjusted"]<.05))


def patterns(data,seeds):
    for seed in seeds:
        src=data[seed,"move","source"]
        arms={p:data[seed,"move",p]["alive"] for p in ("hard","recent","target","older")}
        selected=arms["hard"] and arms["recent"] and arms["older"] and not arms["target"]
        yield dict(seed=seed,entry=src["active"],deep=src["deep"],width=src["width"],
                   response=src["response"],**arms,six=data[seed,"six","hard"]["alive"],
                   specific=int(selected))


def labels(case):
    return str(case[0])+"_"+case[1]+".csv"


def merge(paths):
    out=[]
    for path in paths:
        blob=path.read_bytes()
        first,body=blob.split(b"\n",1)
        require(first.decode()==",".join(run.HEADER) and body.endswith(b"\n"),"table header")
        out.append(body)
    return (",".join(run.HEADER)+"\n").encode()+b"".join(out)


def build(out,main,alt):
    require(set(p.name for p in main.glob("*.csv"))==set(map(labels,CASES)) and
            set(p.name for p in alt.glob("*.csv"))==set(map(labels,CONTROLS)),"case inventory")
    for case in CONTROLS:
        require((main/labels(case)).read_bytes()==(alt/labels(case)).read_bytes(),"alternate drift")
    out.mkdir()
    for i in range(8):
        group=CASES[i*32:(i+1)*32]
        (out/f"windows_{i}.csv").write_bytes(merge(main/labels(k) for k in group))
    (out/"controls.csv").write_bytes(merge(alt/labels(k) for k in CONTROLS))
    a.write(out/"origins.csv",(x for k in CASES for x in a.reduce_case(7,k,main/labels(k))))
    # The comparison is a strict two-arm subset of the original five-arm
    # format. Restore its module-level ordering even if validation fails.
    saved=run.ARMS
    try:
        run.ARMS=ARMS
        data=a.read(7,out/"origins.csv",SEEDS)
        a.write(out/"summary.csv",a.summary(data,SEEDS))
    finally:
        run.ARMS=saved
    a.write(out/"tests.csv",contrast(data,SEEDS))
    flags=list(patterns(data,SEEDS))
    a.write(out/"patterns.csv",flags)
    print("specific",sum(x["specific"] for x in flags),"of",len(flags))


def split(blob,cases,out):
    stream=io.BytesIO(blob)
    top=stream.readline()
    require(top==(",".join(run.HEADER)+"\n").encode(),"panel header")
    for case in cases:
        with (out/labels(case)).open("xb") as f:
            f.write(top)
            for _ in run.schedule(case[1]):
                line=stream.readline()
                require(line.endswith(b"\n"),"incomplete case")
                f.write(line)
    require(not stream.read(),"extra case")


def verify(out,raw=None):
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        for sub in ("main","alternate"):
            (root/sub).mkdir()
        for i in range(8):
            split((out/f"windows_{i}.csv").read_bytes(),CASES[i*32:(i+1)*32],root/"main")
        split((out/"controls.csv").read_bytes(),CONTROLS,root/"alternate")
        if raw:
            for sub in ("main","alternate"):
                for p in (root/sub).iterdir():
                    require(p.read_bytes()==(raw/sub/p.name).read_bytes(),"raw disagreement")
        copy=root/"result"
        build(copy,root/"main",root/"alternate")
        require({x.name for x in out.iterdir()}=={x.name for x in copy.iterdir()} and
                all(x.read_bytes()==(out/x.name).read_bytes() for x in copy.iterdir()),"changed evidence")
        print((out/"tests.csv").read_text().strip())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path,nargs="?",default=HERE/"data")
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--run",action="store_true")
    cli.add_argument("--jobs",type=int,default=5)
    opts=cli.parse_args()
    check_keys(opts.archive)
    if opts.run:
        require(opts.raw is not None,"specify --raw")
        simulate(opts.raw,opts.jobs)
    if opts.raw and not opts.out.exists():
        build(opts.out,opts.raw/"main",opts.raw/"alternate")
    verify(opts.out,opts.raw)
