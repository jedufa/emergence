"""Audit two placements, policy founders and the matched low/gradual histories."""
import argparse
import csv
from pathlib import Path
if __package__:
    from .run import HEADER, KEYS, ARMS, a, stages
else:
    from run import HEADER, KEYS, ARMS, a, stages

PARENTS = {"flat": ("wait",6), "gradual": ("rise",6), "blind": ("rise",6)}


def validate(seed, arm, rows, route="panel"):
    spec = stages(arm, route)
    t = a.validate(seed,arm,[r[5:] for r in rows],spec=spec,parents=PARENTS)
    for (phase,i),r in zip(spec,rows):
        v=t[phase,i]
        n,first,g,both,risk=map(int,r[:5])
        expected = 144+32*i if phase=="rise" else 144 if phase in ("source","wait") else 384
        a.require(n==(127 if arm=="near" else 0) and risk==expected,"neighbors or risk")
        parent = (phase,i-1) if i>1 or phase=="source" else PARENTS.get(phase,("source",24))
        old=t.get(parent,{"births_two":0,"births_next":0,"first_grand":0})
        prev=old["first_grand"]
        a.require(0<=both<=g and 0<=both-old["births_two"]<=g-old["births_next"]<=v["births"]
                  and (first>0)==(g>0) and 0<=first<=v["start"]+v["ticks"]
                  and (first==prev if prev else (not first or first>v["start"])),"ancestry")
        v.update(first_grand=first,births_next=g,births_two=both)
    return t


def summary(seed,arm,t):
    v=a.summary(t)
    early=t["source",1]
    result=dict(seed=seed,arm=arm,first_grand=early["first_grand"],early_births=early["births"],
                children_reproduced=early["births_next"],both=early["births_two"],
                early=early["active"],**v)
    for phase in ("flat","gradual","blind"):
        result[phase]=t[phase,4]["active"] if arm=="near" else None
    return result


def read(panel,keys=KEYS):
    data={}
    with panel.open(newline="") as src:
        reader=csv.reader(src)
        a.require(next(reader,None)==HEADER,"header")
        for k in keys:
            for arm in ARMS:
                rows=[next(reader,[]) for _ in stages(arm)]
                data[k,arm]=summary(k,arm,validate(k,arm,rows))
        a.require(next(reader,None) is None,"trailing data")
    return data


def comparisons(rows):
    for name in ("children_reproduced","both","early","present","alive","short","flat","blind"):
        first = "alive" if name=="short" else "gradual" if name in ("flat","blind") else name
        other = "near" if name in ("short","flat","blind") else "split"
        x=[int(rows[k,"near"][first]>0) for k in KEYS]
        y=[int(rows[k,other][name]>0) for k in KEYS]
        result=a.exact([i-j for i,j in zip(x,y)])
        result["adjusted"]=min(1,8*result["p"])
        yield dict(first="near_"+first,second=other+"_"+name,first_count=sum(x),
                   second_count=sum(y),**result)


def analyze(panel, directory):
    data=read(panel)
    directory.mkdir(parents=True)
    a.write(directory/"origins.csv",data.values())
    a.write(directory/"effects.csv",comparisons(data))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("directory",type=Path)
    args=cli.parse_args()
    analyze(args.panel,args.directory)
