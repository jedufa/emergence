"""Check identity intervention reproducibility and all paired contrasts."""
import argparse
import csv
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.families.parity import (
    HEADER, SEEDS, SIGNS, DURATIONS, require, screen)
from examples.research.duet.experience.upkeep.analyze import write,exact


def read(panel):
    cases={}
    control=[]
    alternate=[]
    with panel.open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==HEADER,"unexpected identity header")
        for seed in SEEDS:
            for name in SIGNS:
                for d in DURATIONS:
                    rows=[next(reader,[]) for _ in range(2)]
                    require(all(len(r)==len(HEADER) and r[0]==name for r in rows),
                            "identity condition")
                    v=screen.validate(seed,"independent",d,[r[1:] for r in rows])
                    cases[seed,name,d]=dict(v,identity=name)
                    if seed in SEEDS[::32]:
                        alternate.extend(rows)
                        if name=="native":
                            control.extend(rows)
            for d in DURATIONS:
                a,b=[cases[seed,k,d] for k in ("native","founders")]
                require(all(a[k]==b[k] for k in ("first_birth","first_gathers","mutual")),
                        "changed before a newborn acted")
                if not a["first_birth"]:
                    require(dict(b,identity="native")==a,"unborn agents changed outcome")
    return cases,control,alternate


def comparisons(rows):
    def contrast(x,y,k):
        values=[[int(rows[(s,)+cell][k]>0) for s in SEEDS] for cell in (x,y)]
        # Keep the new family of ten separate from the original screen.
        q=exact([a-b for a,b in zip(*values,strict=True)])
        q["adjusted"]=min(1,10*q["p"])
        return dict(first=x[0],opening_first=x[1],second=y[0],opening_second=y[1],
                    endpoint=k,n_first=sum(values[0]),n_second=sum(values[1]),**q)
    for name in SIGNS:
        yield contrast((name,2400),(name,0),"alive4800")
    for name in SIGNS[1:]:
        for endpoint in ("two","alive4800"):
            yield contrast(("native",2400),(name,2400),endpoint)


def groups(rows):
    for name in SIGNS:
        for d in DURATIONS:
            vals=[rows[s,name,d] for s in SEEDS]
            yield dict(identity=name,opening=d,n=len(vals),
                       **{k:sum(r[k]>0 for r in vals)
                          for k in ("first_birth","two","alive2400","alive4800")})


def analyze(root,out):
    data,control,alt=read(root/"panel.csv")
    for label,rows in (("native",control),("alternate",alt)):
        with (root/(label+".csv")).open(newline="") as src:
            require(list(csv.reader(src))==[HEADER,*rows],"changed "+label+" build")
    out.mkdir(parents=True)
    write(out/"origins.csv",data.values())
    write(out/"groups.csv",groups(data))
    write(out/"effects.csv",comparisons(data))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    analyze(args.raw,args.out)
