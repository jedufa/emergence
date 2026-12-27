"""Separate pedigree, chosen copies and direct-edge retention in the S2400 discovery."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin_link import all_births as walk, difference as d, trace as t
from examples.research.duet.experience.origin_link.trace import require,write

EDGE=("edge",2,0)
ADDRESS=t.layout(3).index(EDGE)
FOCAL=walk.FOCAL[EDGE]
# Post hoc queries. Three first carriers from periods.csv and the traced fifth tag.
STARTS=((124328,0),(126442,0),(127546,0),FOCAL)
WATCH=sorted({u for u,h in STARTS} | {123750,123783,126438,126833,127972,128098})


def analyze(raw,out):
    births,snaps=t.read(raw)
    copies,_,rows=t.trace(births,{**snaps,0:dict.fromkeys(WATCH)})
    index={(r["uid"],r["side"]):r for r in rows}

    # All parents count in the pedigree, regardless of which copy they gave.
    flags={u:1<<i for i,u in enumerate(WATCH)}
    ancestors=dict.fromkeys(range(1,257),0)
    first={}
    for u,(tick,a,b) in births.items():
        ancestors[u]=ancestors[a]|ancestors[b]|flags.get(u,0)
        for p in (a,b):
            if p in flags:
                first.setdefault(p,tick+1)
    require(not ancestors[FOCAL[0]] & flags[127546],"unexpected descent")

    # Count chosen-copy paths backwards from every actual homolog, excluding
    # extra requests for lost lines. Distinguish copies and distinct owners.
    census={}
    for step,agents in snaps.items():
        paths=Counter()
        owners=Counter()
        tags=Counter()
        for u,(pair,_,_,_) in agents.items():
            seen=set()
            for h,(n,values) in enumerate(pair):
                point=u,h
                c=copies[point]
                require(c.n==n and tuple(c.values[k] for k in t.layout(n))==values,"copy mismatch")
                if EDGE in c.tag:
                    tags[c.tag[EDGE]]+=1
                while point in index:
                    paths[point]+=1
                    seen.add(point)
                    r=index[point]
                    point=r["parent"],r["donor"]
                require(point[0]<=256,"incomplete path")
            owners.update(seen)
        census[step]=paths,owners,tags

    def record(point):
        u,h=point
        r=index[point]
        v=copies[point]
        g=t.express([copies[u,j] for j in (0,1)])
        item=dict(step=r["step"],uid=u,side=h,parent=r["parent"],donor=r["donor"],
                  first_child=first.get(u),before=r["before"],width=v.n,edits=r["edits"],
                  first_four=sum(v.tag.get(k)==p for k,p in walk.FOCAL.items() if k!=EDGE),
                  direct=v.values.get(EDGE,0),strand=" ".join(map(str,d.pattern(v.values))),
                  paired=" ".join(map(str,d.pattern(g))),aligned=int(d.favorable(g)))
        for step,(paths,owners,tags) in census.items():
            item[f"family_{step}"]=sum(bool(ancestors[x]&flags[u]) for x in snaps[step])
            item[f"paths_{step}"]=paths[point]
            item[f"owners_{step}"]=owners[point]
            item[f"retained_{step}"]=tags[point]
        return item

    last=index[FOCAL]["step"]
    edits=[pt for pt,r in index.items() if r["step"]<=last and
           any(paths[pt] for paths,_,_ in census.values()) and
           any(int(e.split(":")[0])==ADDRESS for e in r["edits"].split())]
    require(edits==[(123750,0),FOCAL],"unexpected direct point edit")
    require(all(record(k)["aligned"] and record(k)["first_four"]==4 and
                copies[k].tag[EDGE]==k for k in STARTS),"first carrier status")
    require(census[57600][0][123750,0]==census[57600][0][123783,1]==83 and
            not census[72000][0][123750,0] and not copies[123783,1].values.get(EDGE,0),
            "earlier lineage changed")
    out.mkdir(parents=True)
    write(out/"edits.csv",map(record,edits))
    write(out/"family.csv",map(record,product(WATCH,(0,1))))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    analyze(args.raw,args.out)
