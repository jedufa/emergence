"""Check the exact algebra of the three-unit comparator and attribute the surviving links."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.origin_link import trace as t
from examples.research.duet.experience.origin_link.trace import sign,clip,require,write

KEYS=[("input",0),("input",1),("input",2),("edge",1,0),("edge",2,1),("edge",2,0)]
TAGS=[("input",0),("motor",2,0),("edge",2,1),("edge",1,0),("edge",2,0)]


def pattern(g):
    return tuple(sign(g.get(k,0)) for k in KEYS)


def detector(sig):
    s,b,c,x,y,z=sig
    return s*x*y if s and not b and not c and x*y and z==-x*y else 0


def favorable(g):
    return detector(pattern(g))*(g.get(("motor",2,0),0)-g.get(("motor",2,5),0))>0


def check_table(sig):
    """Enumerate all bounded pairs using the network update at three successive steps."""
    orientation=detector(sig)
    require(orientation,"not a comparison")
    s,b,c,x,y,z=sig
    positive=zero=negative=0
    for older in range(1024):
        # The second step's stored unit 1 relays the first step's stored unit 0.
        first=clip(s*older,1023)
        for second in range(1024):
            h0=clip(s*second,1023)
            h1=clip(b*second+x*first,1023)
            # c=0. The newest observation cannot change the comparison.
            value=clip(z*h0+y*h1,1023)
            require(value==orientation*(older-second),"comparison disagrees")
            positive+=value>0
            zero+=value==0
            negative+=value<0
    return dict(pattern=" ".join(map(str,sig)),orientation=orientation,
                positive=positive,negative=negative,zero=zero,checked=positive+negative+zero)


def ancestry(rows,u,h):
    table={(r["uid"],r["side"]):r for r in rows}
    line=[]
    while u>256:
        r=table[u,h]
        line.append(r)
        u,h=r["parent"],r["donor"]
    return list(reversed(line))


def enumerate_detectors(births,snapshots,copies):
    for d,agents in snapshots.items():
        for u,(_,hidden,_,history) in sorted(agents.items()):
            strands=[copies[u,s] for s in (0,1)]
            g=t.express(strands)
            sig=pattern(g)
            q=detector(sig)
            first,second,older=(*history,0,0,0)[:3]
            value=hidden[2] if len(hidden)>=3 else None
            if q:
                require(value==q*(clip(older,1023)-clip(second,1023)),"observed state")
            rest=g.get(("motor",2,0),0)
            gather=g.get(("motor",2,5),0)
            contribution=96*sign(value)*(rest-gather) if value is not None else 0
            yield dict(step=d,uid=u,sig=" ".join(map(str,sig)),compare=int(bool(q)),q=q,
                       positive=int(favorable(g)),rest=rest,gather=gather,age=d-births[u][0]-1,
                       A=first,B=second,C=older,unit_2=value,rest_minus_gather=contribution)


def analyze(births,snapshots,out):
    copies,_,rows=t.trace(births,snapshots)
    data=list(enumerate_detectors(births,snapshots,copies))
    signs=sorted({tuple(map(int,r["sig"].split())) for r in data if r["compare"]})
    require(signs,"no exact difference detector observed")
    # Use the whole population of aligned detector carriers for each component.
    # Do not silently drop opposite-sign contributions to the diploid values.
    counts=Counter()
    for r in data:
        if not r["positive"]:
            continue
        d,u=r["step"],r["uid"]
        for h in (0,1):
            material=copies[u,h]
            for k in TAGS:
                if k in material.tag:
                    v,s=material.tag[k]
                    counts[d,t.label(k),v,s,sign(material.values[k])]+=1
    tags=[dict(step=d,role=k,origin=v,side=s,arose=births[v][0]+1,polarity=sign_,copies=n)
          for (d,k,v,s,sign_),n in sorted(counts.items())]
    require(tags,"no aligned carriers")
    selected={}
    for role in map(t.label,TAGS):
        group=[r for r in tags if r["role"]==role and r["step"]==72000]
        selected[role]=min(group,key=lambda r:(-r["copies"],r["origin"],r["side"]))
    focal={(r["origin"],r["side"]) for r in selected.values()}
    # A sampled terminal copy cannot establish the date of the world's first detector.
    # Select the smallest terminal ID and strand among copies carrying all five origins.
    joint=[]
    for d in t.ENDPOINTS:
        actors={r["uid"] for r in data if r["step"]==d and r["positive"]}
        for u,h in product(sorted(actors),(0,1)):
            c=copies[u,h]
            if {c.tag.get(k) for k in TAGS}==focal:
                joint.append(dict(step=d,uid=u,side=h,standalone=int(favorable(c.values))))
    require(any(r["step"]==72000 for r in joint),"the five tags never coexisted")
    witness=next(r for r in joint if r["step"]==72000)
    line=ancestry(rows,witness["uid"],witness["side"])
    # Request the opposite homolog as well, even when it left no recorded final strand.
    people={r["uid"]:None for r in line}
    both,_,_=t.trace(births,{0:people})
    require(all(both[k]==copies[k] for k in copies if k[0] in people),"strand disagrees")
    for r in line:
        u,h=r["uid"],r["side"]
        pair=[both[u,j] for j in (0,1)]
        g=pair[h].values
        genome=t.express(pair)
        event=(u,h)
        r.update(role=" ".join(k for k,v in selected.items() if event==(v["origin"],v["side"])),
                 strand_pattern=" ".join(map(str,pattern(g))),strand_aligned=int(favorable(g)),
                 agent_pattern=" ".join(map(str,pattern(genome))),agent_aligned=int(favorable(genome)),
                 retained=sum(both[u,h].tag.get(k) in focal for k in TAGS))
    require(len(focal)==5 and sum(bool(r["role"]) for r in line)==5,"broken attribution")
    out.mkdir(parents=True)
    write(out/"detectors.csv",data)
    write(out/"patterns.csv",[check_table(s) for s in signs])
    write(out/"tags.csv",tags)
    write(out/"shared.csv",joint)
    write(out/"chain.csv",line)
    print("Selected line",witness)
    for d in t.ENDPOINTS:
        group=[r for r in data if r["step"]==d]
        chosen=[r for r in joint if r["step"]==d]
        print(d,len(group),sum(r["compare"] for r in group),sum(r["positive"] for r in group),
              len(chosen),len({r["uid"] for r in chosen}),sum(r["standalone"] for r in chosen))
    for k in ("strand_aligned","agent_aligned"):
        print(k,next((r["step"] for r in line if r[k]),None))
    for name,row in selected.items():
        print(name,row["arose"],row["origin"],row["side"],row["copies"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    analyze(*t.read(args.raw),args.out)
