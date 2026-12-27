"""Confirm the shared-then-owner comparison on 64 independent paired draws."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.carry_fresh.run import SPEC, SEEDS, a, cases, validate


def read(path):
    data = {}
    with path.open(newline="") as src:
        reader = csv.reader(src)
        a.require(next(reader,None)==a.HEADER,"header")
        for key in cases():
            rows = [next(reader,[]) for _ in SPEC]
            t = validate(key,rows)
            v = a.summary({(p,j):x for (p,j),x in t.items() if p!="hard" or j<=4})
            data[key] = dict(v,late_alive=int(t["hard",16]["active"]>0),
                             late_end=t["hard",16]["active"],flag=int(v["response"]>=Fraction(1,4)),
                             hard_fee=sum(t["hard",i]["paid"] for i in range(1,17)))
        a.require(next(reader,None) is None,"trailing input")
    return data


def effects(rows):
    pairs = [(rows[k,"pool128"],rows[k,"own128"]) for k in SEEDS]
    for metric in ("alive","late_alive","width","response","short","third"):
        if metric in ("short","third"):
            xs = [p["alive"]-p[metric] for p,q in pairs]
        else:
            xs = [p[metric]-q[metric] for p,q in pairs
                  if metric!="width" or (p["present"] and q["present"])]
        counts = a.exact(xs)
        counts["adjusted"] = min(1,6*counts["p"])
        yield dict(effect=metric,**counts)


def analyze(panel,out):
    data = read(panel)
    out.mkdir(parents=True)
    a.write(out/"origins.csv",(dict(seed=k,arm=arm,**v) for (k,arm),v in data.items()))
    a.write(out/"effects.csv",effects(data))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    analyze(args.panel,args.out)
