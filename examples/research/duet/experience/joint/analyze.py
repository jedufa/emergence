"""Audit all four histories per seed and test the five locked comparisons."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.joint.run import a, ARMS, CASES, SEEDS, SPEC, label, validate


def read(path):
    data={}
    with path.open(newline="") as src:
        reader=csv.reader(src)
        a.require(next(reader,None)==["condition",*a.HEADER],"column names")
        for seed,arm in CASES:
            rows=[next(reader,[]) for _ in SPEC]
            a.require(all(r[:1]==[arm] for r in rows),"missing cell")
            t=validate((seed,label(arm)),[r[1:] for r in rows])
            v=a.summary({(p,i):x for (p,i),x in t.items() if p!="hard" or i<=4})
            data[seed,arm]=dict(v,final=t["hard",16]["active"],success=int(t["hard",16]["active"]>0),
                                flag=int(v["response"]>=Fraction(1,4)))
        a.require(next(reader,None) is None,"extra cell")
    return data


def check_direct(panel, forward, reverse):
    """Check two separately built passes, retaining the order inside each history."""
    def blocks(path):
        header, *rows = path.read_bytes().splitlines(keepends=True)
        n = len(SPEC)
        a.require(header == (",".join(["condition", *a.HEADER]) + "\n").encode(),
                  "direct header")
        a.require(rows and len(rows) % n == 0, "partial history")
        return [rows[k:k+n] for k in range(0, len(rows), n)]

    expected = blocks(panel)
    combined = blocks(forward) + blocks(reverse)[::-1]
    a.require(len(expected) == len(CASES) and combined == expected,
              "native debit replay differs")


def effects(rows):
    for x,y in (("S60","P60"),("S60","S40"),("S60","P40"),("S40","P40"),("P60","P40")):
        counts=a.exact([rows[k,x]["success"]-rows[k,y]["success"] for k in SEEDS])
        counts["adjusted"]=min(1,5*counts["p"])
        yield dict(first=x,second=y,**counts)


def analyze(panel,out):
    data=read(panel)
    out.mkdir(parents=True)
    a.write(out/"origins.csv",(dict(seed=k,arm=c,**v) for (k,c),v in data.items()))
    a.write(out/"effects.csv",effects(data))
    a.write(out/"interaction.csv",(
        dict(seed=s,difference=sum(sign*data[s,c]["success"]
                                   for sign,c in zip((1,-1,-1,1),ARMS))) for s in SEEDS))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    analyze(args.panel,args.out)
