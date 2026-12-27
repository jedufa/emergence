"""Charge only units lying on an expressed sensor-to-motor path."""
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

COLUMNS = ["eligible_exposure","eligible_paid_width","eligible_width","none_eligible"]
HEADER = a.HEADER+COLUMNS
CASES = [(k,p) for k in a.KEYS for p in (128,32)]


def validate(key,rows):
    seed,p=key
    name="connected"+str(p)
    spec=a.schedule("own"+str(p))
    t=a.validate(seed,name,[r[:-4] for r in rows],spec=spec)
    for i,r in zip(spec,rows):
        v=t[i]
        e,w,z,n=map(int,r[-4:])
        a.require(v["paid"]<=w<=min(e,v["payer_width"]) and e<=v["exposure"]
                  and v["zero_width"]<=n<=v["active"]-v["deep"] and
                  v["active"]-n+2*v["deep"]<=z<=v["power"],"invalid exposure")
        v.update(zip(COLUMNS,(e,w,z,n)))
    return t


def run(path,jobs):
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work:
        exe=Path(work)/"world"
        subprocess.run(["g++","-std=c++20","-O3","-DDUET_UNITS=2","-fno-strict-aliasing",
                        HERE/"world.cpp","-o",exe],check=True)

        def one(case):
            seed,p=case
            raw=subprocess.run([exe],text=True,input=f"{seed} {p}\n",capture_output=True,check=True)
            rows=[r+s for r,s in zip(csv.reader(raw.stdout.splitlines()),csv.reader(raw.stderr.splitlines()),strict=True)]
            validate(case,rows)
            return rows

        with path.open("x",newline="") as out,ThreadPoolExecutor(jobs) as pool:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(HEADER)
            for i,rows in enumerate(pool.map(one,CASES),1):
                writer.writerows(rows)
                out.flush()
                if not i%4:
                    print(f"{i}/{len(CASES)} in {time.monotonic()-start:.1f}s",flush=True)


def read(path):
    data={}
    with path.open(newline="") as src:
        reader=csv.reader(src)
        a.require(next(reader,None)==HEADER,"header")
        for key in CASES:
            data[key]=validate(key,[next(reader,[]) for _ in range(40)])
        a.require(next(reader,None) is None,"trailing data")
    return data


def summaries(data):
    for (seed,p),t in data.items():
        v=a.summary(t)
        mild=[t["source",i] for i in range(1,25)]
        end=mild[-1]
        yield dict(seed=seed,denom=p,**v,eligible_exposure=sum(r["eligible_exposure"] for r in mild),
                   eligible_payer=sum(r["eligible_paid_width"] for r in mild),
                   connected=a.ratio(end["eligible_width"],end["active"]),
                   no_path=a.ratio(end["none_eligible"],end["active"]))


def contrasts(rows,original):
    for denom in (128,32):
        pairs=[(rows[k,denom],original[k,"own"+str(denom)]) for k in a.KEYS]
        for metric in ("first_deep","deep","alive","short","zero","third"):
            def pair(v,w):
                if metric=="first_deep":
                    return int(v[metric]>0)-int(w[metric]>0)
                if metric in ("short","zero","third"):
                    return v["alive"]-v[metric]
                return v[metric]-w[metric]

            result=a.exact([pair(v,w) for v,w in pairs])
            result["adjusted"]=min(1,12*result["p"])
            yield dict(denom=denom,metric=metric,**result)


def analyze(panel, original, directory):
    rows={(r["seed"],r["denom"]):r for r in summaries(read(panel))}
    ref={k:a.summary(t) for k,t in a.read(original).items()}
    directory.mkdir(parents=True)
    a.write(directory/"origins.csv",rows.values())
    a.write(directory/"effects.csv",contrasts(rows,ref))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("--jobs",type=int,default=2,choices=range(1,17))
    cli.add_argument("--analyze",nargs=2,type=Path,metavar=("UPKEEP","DIRECTORY"))
    args=cli.parse_args()
    if args.analyze:
        analyze(args.panel,*args.analyze)
    else:
        run(args.panel,args.jobs)
