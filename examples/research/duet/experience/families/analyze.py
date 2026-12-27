"""Check conditional ancestry, targeted changes and household-level histories."""
import argparse
import csv
from pathlib import Path
import sys
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.families.run import (
    COLUMNS, MODES, eligible, family, inputs, require, validate)
from examples.research.duet.experience.upkeep.analyze import write


def read(path,counts):
    rows={}
    with path.open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==COLUMNS,"intervention header")
        for record in counts:
            for case in inputs(record):
                row=validate(case,next(reader,[]))
                seed,m,u=case[:3]
                rows[seed,m,u]=row
        require(next(reader,None) is None,"trailing histories")
    return rows


def summary(roots,table):
    for group in ("first","unrepresented_first","represented_first","ancestor","missed_control"):
        subset=[v for v in roots if {
            "first":True, "unrepresented_first":not v["first_reach"],
            "represented_first":v["first_reach"]>0,"ancestor":True,
            "missed_control":not v["ordinary_end"]}[group]]
        name="ancestor" if group in ("ancestor","missed_control") else "first"
        if not subset:
            continue
        def row(r,i):
            return table[r["seed"],i,r[name+"_child"]]
        for mode in range(1,7 if name=="ancestor" else 5):
            data=[row(r,mode) for r in subset]
            yield dict(group=group,mode=MODES[mode],n=len(data),
                       alive=sum(x["end"]>0 for x in data),
                       reproduced=sum(x["pair_births"]>0 for x in data),
                       same_step=sum(x["same_step"] for x in data),
                       mean_end=sum(x["end"] for x in data)/len(data),
                       births=sum(x["births"] for x in data),
                       only_gap=sum(x["end"]>0 and not row(r,1)["end"]
                                    for x,r in zip(data,subset)) if mode==2 else None,
                       only_cancel=sum(x["end"]>0 and not row(r,2)["end"]
                                       for x,r in zip(data,subset)) if mode==1 else None)


def analyze(panel,root,out):
    base,cases=eligible(panel)
    require(set(p.name for p in (root/"ledger").iterdir())=={f"{s}.z" for s in base},
            "missing or unexpected ledger")
    roots=[]
    for seed in base:
        blob=zlib.decompress((root/"ledger"/f"{seed}.z").read_bytes())
        v=family(blob,seed,cases[seed,"independent",2400])
        v["ordinary_end"]=cases[seed,"independent",0]["alive4800"]
        roots.append(v)
    data=read(root/"panel.csv",roots)
    alt=read(root/"alternate.csv",roots[:4])
    require(all(data[k]==v for k,v in alt.items()),"alternate intervention disagrees")
    out.mkdir(parents=True)
    write(out/"families.csv",roots)
    write(out/"summary.csv",summary(roots,data))
    write(out/"cases.csv",[dict(v,change=MODES[v["mode"]],alive=int(v["end"]>0),
                        extinction=None if v["end"] else v["ticks"]) for v in data.values()])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("opening_panel",type=Path)
    cli.add_argument("raw",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    analyze(args.opening_panel,args.raw,args.out)
