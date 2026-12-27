"""Reconstruct transmitted memory from zero using only identities, dates and the founder seed."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from functools import reduce
from hashlib import sha256
from itertools import combinations
import json
from operator import xor
from pathlib import Path
from struct import unpack_from
import sys
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.crosscheck.test_diploid_oracle import (
    OLD, MASK, clip, draws, layout, rotate, sign)
from examples.research.duet.experience.opening.replay import EVENT
from examples.research.duet.experience.upkeep.analyze import require, write

SEED=4130827752
TRIPLES=tuple(combinations(range(6),3))
ENDPOINTS=(57600,72000)
NATIVE_BYTES=265472


def key(tick):
    # Rebuild the world-1 epoch-3 key, with no reads from a recorded state.
    a=SEED ^ rotate(1,13) ^ rotate(tick,3) ^ 0x9e3779b9 ^ 3
    b=rotate(SEED,11) ^ rotate(1,19) ^ rotate(tick,9) ^ 0xbb67ae85
    a=(a+rotate(b,15))&MASK
    b^=rotate(a,21)
    return (a+rotate(b,9))&MASK,b


@dataclass
class Material:
    n: int
    values: dict
    tag: dict


def update(old,tick,child,side):
    """Apply edits in physical order and retain the origin of each uninterrupted sign."""
    seed=key(tick)
    labels=layout(old.n)
    changed=old.values.copy()
    tags=old.tag.copy()
    changes=[]
    tape=OLD+list(labels[22:])
    if old.n:
        for i in range(0,len(tape),4):
            words=draws(seed,0x71cf03,child,side,i//4)
            for name,w in zip(tape[i:i+4],words):
                if w%1024>=8 or name not in changed:
                    continue
                prev=changed[name]
                x=clip(prev+(1 if w&1024 else -1),3)
                if x!=prev:
                    changes.append(f"{labels.index(name)}:{prev}>{x}")
                    changed[name]=x
                    if not x:
                        del tags[name]
                    elif not prev:
                        tags[name]=(child,side)
    size=draws(seed,0x71d101,child,side)[0]%1024
    n=max(0,min(6,old.n+int(size<24)-int(24<=size<48)))
    bases={name:changed.get(name,0) for name in layout(n)}
    origins={k:tags[k] for k,v in bases.items() if v}
    return Material(n,bases,origins)," ".join(changes)


def snapshot(raw):
    """Read the recorded two homologs, age, available balances and hidden state."""
    words=unpack_from("<16I",raw,31936)
    ids=unpack_from("<512Q",raw,32000)
    p=NATIVE_BYTES
    agents={}
    for s,u in enumerate(ids):
        if not (words[s//32]>>(s%32))&1:
            continue
        require(u not in agents and u>256,"reused ID")
        copies=[]
        for _ in range(2):
            n,=unpack_from("<i",raw,p)
            require(0<=n<=6,"width")
            nbytes=len(layout(n))
            copies.append((n,unpack_from(f"<{nbytes}b",raw,p+4)))
            p+=nbytes+4
        p+=16  # two silent pairs
        n=max(a for a,_ in copies)
        state=unpack_from(f"<{n}i",raw,p)
        age,=unpack_from("<i",raw,p+4*n)
        require(0<=age<=511,"age")
        p+=4*(n+1)
        history=unpack_from(f"<{min(6,age)}i",raw,p)
        p+=4*min(6,age)+8*min(age,2)
        agents[u]=(copies,state,age,history)
    require(p==len(raw),"incorrect frame width")
    return agents


def read(raw):
    plan=json.loads((HERE.parent/"opening/shared.json").read_text())
    require(plan["seed"]==SEED and plan["name"]=="S2400" and
            sha256((raw/"ledger.csv").read_bytes()).hexdigest()==plan["files"]["ledger.csv"],
            "unrecognized ledger")
    births={}
    snapshots={}
    with (raw/"states.bin").open("rb") as states, (raw/"events.bin").open("rb") as events, \
         (raw/"ledger.csv").open(newline="") as src:
        for r in csv.DictReader(src):
            t=int(r["completed"])
            frame=states.read(int(r["state_bytes"]))
            logs=events.read(int(r["events"])*EVENT.size)
            require(sha256(frame).hexdigest()==r["state_sha256"] and
                    sha256(logs).hexdigest()==r["events_sha256"],"wrong event or state")
            for tick,_,u,a,b,kind,_,_,_ in EVENT.iter_unpack(logs):
                if kind==2:
                    require(u not in births and 0<a<b<u and tick<t,"invalid birth")
                    births[u]=(tick,a,b)
            if t in ENDPOINTS:
                snapshots[t]=snapshot(frame)
        require(not states.read(1) and not events.read(1) and len(births)==204175 and
                [len(snapshots[d]) for d in ENDPOINTS]==[512,508],"missing or extra data")
    return births,snapshots


def trace(births,snapshots):
    # Only request ancestral transmissions of actual terminal copies.
    todo=[(u,h) for sample in snapshots.values() for u in sample for h in (0,1)]
    parent={}
    while todo:
        child,h=todo.pop()
        if child<=256 or (child,h) in parent:
            continue
        t,x,y=births[child]
        draw=reduce(xor,draws(key(t),0x71cf02,child))
        ancestor=((x,y)[h],(draw>>h)&1)
        parent[child,h]=ancestor
        todo.append(ancestor)
    origin={}
    cache={}
    rows=[]
    for (u,h),(p,d) in sorted(parent.items()):
        t=births[u][0]
        if p<=256:
            old=Material(0,{},{})
            origin[p,d]=(p,d,0)
        else:
            require(births[p][0]<t,"bad event order")
            old=cache[p,d]
        g,edits=update(old,t,u,h)
        cache[u,h]=g
        f,fh,steps=origin[p,d]
        origin[u,h]=(f,fh,steps+1)
        rows.append(dict(step=t+1,uid=u,side=h,parent=p,donor=d,founder=f,
                         founder_side=fh,transmissions=steps+1,before=old.n,width=g.n,
                         edits=edits))
    return cache,origin,rows


def express(copies):
    return {name:sum(c.values.get(name,0) for c in copies) for name in layout(max(c.n for c in copies))}


def reconstruct(g,n,history):
    values=[0]*n
    for v in reversed(history):
        values=[clip(sign(g["input",i])*v+
                     sum(sign(g["edge",i,j])*values[j] for j in range(i)),1023)
                for i in range(n)]
    return tuple(values)


def present(g,path):
    i,j,k=path
    return bool(g.get(("input",i),0) and g.get(("edge",j,i),0) and g.get(("edge",k,j),0)
                and g["motor",k,0]!=g["motor",k,5])


def roles(path):
    i,j,k=path
    return [("input",i),("edge",j,i),("edge",k,j),("motor",k,0),("motor",k,5)]


def label(name):
    kind,*parts=name
    if kind=="edge":
        parts=parts[::-1]
    return "_".join([kind,*map(str,parts)])


def summarize(births,snapshots,out):
    copies,origin,rows=trace(births,snapshots)
    counts={d:Counter() for d in ENDPOINTS}
    tags=[]
    live=[]
    for d,agents in snapshots.items():
        donors=Counter()
        for u,(recorded,h,age,history) in sorted(agents.items()):
            require(births[u][0]+1+age==d,"birth date versus age")
            pair=[copies[u,s] for s in (0,1)]
            for s,c in enumerate(pair):
                require((c.n,tuple(c.values[k] for k in layout(c.n)))==recorded[s],"alleles")
                f,side,steps=origin[u,s]
                donors[f,side]+=1
                live.append(dict(step=d,uid=u,side=s,width=c.n,founder=f,founder_side=side,
                                 transmissions=steps))
            g=express(pair)
            require(reconstruct(g,len(h),history)==h,"hidden values")
            for path in TRIPLES:
                counts[d][path]+=present(g,path)
    chosen=min(TRIPLES,key=lambda x:(-counts[57600][x],x))
    require(counts[57600][chosen]>0,"no eligible pathway")
    for d,agents in snapshots.items():
        for u in sorted(agents):
            pair=[copies[u,s] for s in (0,1)]
            g=express(pair)
            if not present(g,chosen):
                continue
            for name in roles(chosen):
                for h,c in enumerate(pair):
                    if name in c.tag:
                        first,side=c.tag[name]
                        tags.append(dict(step=d,uid=u,strand=h,role=label(name),allele=c.values[name],
                                         combined=g[name],origin=first,origin_side=side,
                                         arose=births[first][0]+1))
    totals=defaultdict(set)
    multiplicity=Counter()
    for r in tags:
        k=tuple(r[t] for t in ("step","role","arose","origin","origin_side"))
        totals[k].add(r["uid"])
        multiplicity[k]+=1
    group=[dict(step=t,role=role,arose=when,origin=u,origin_side=s,copies=multiplicity[k],
                carriers=len(totals[k])) for k in sorted(totals) for t,role,when,u,s in [k]]
    out.mkdir(parents=True)
    write(out/"transmissions.csv",rows)
    write(out/"copies.csv",live)
    write(out/"paths.csv",[dict(i=i,j=j,k=k,source=counts[57600][i,j,k],
               end=counts[72000][i,j,k],chosen=int((i,j,k)==chosen)) for i,j,k in TRIPLES])
    write(out/"markers.csv",tags)
    write(out/"origins.csv",group)
    print(f"Checked {len(rows)} distinct transmissions into {len(live)} copies. Selected {chosen}",
          counts[57600][chosen],counts[72000][chosen],flush=True)
    return chosen


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    summarize(*read(args.raw),args.out)
