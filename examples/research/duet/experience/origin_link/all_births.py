"""Audit every recorded birth in the S2400 discovery, including lost lineages."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin_link import difference as d, trace as t
from examples.research.duet.experience.origin_link.trace import require, write

FOCAL=dict(zip(d.TAGS,[(63306,0),(98476,1),(101180,0),(116174,0),(128238,1)],strict=True))


@dataclass
class Agent:
    born: int
    strands: list
    aligned: bool
    ancestry: int
    joint: bool


def has_all(c):
    return all(c.tag.get(k)==v for k,v in FOCAL.items())


def make_child(e,live):
    tick,_,u,a,b,_,_,_,_=e
    require(0<a<b<u and live[a].born<=tick and live[b].born<=tick,"parent before birth")
    word=t.reduce(t.xor,t.draws(t.key(tick),0x71cf02,u))
    old=[live[k].strands[(word>>h)&1] for h,k in enumerate((a,b))]
    left,right=[t.update(c,tick,u,h) for h,c in enumerate(old)]
    new=[left[0],right[0]]
    g=t.express(new)
    aligned=d.favorable(g)
    joint=any(map(has_all,new))
    child=Agent(tick+1,new,aligned,live[a].ancestry|live[b].ancestry,joint)
    if not aligned:
        return child,None
    original=t.express(old)
    single=sum(d.favorable(c.values) for c in old)
    pair=d.favorable(original)
    mode="single" if single else ("pair" if pair else "edited")
    return child,dict(first=tick+1,uid=u,parent_a=a,parent_b=b,donor_a=word&1,donor_b=(word>>1)&1,
        parental=int(live[a].aligned)+int(live[b].aligned),standalone=single,
        before_pair=int(pair),mode=mode,unedited=" ".join(map(str,d.pattern(original))),
        final=" ".join(map(str,d.pattern(g))),changes_a=left[1],changes_b=right[1],
        width_a=left[0].n-old[0].n,width_b=right[0].n-old[1].n,joint=int(joint))


def check_snapshot(step,live,raw):
    frame=t.snapshot(raw)
    require(frame.keys()==live.keys(),"census IDs")
    totals=Counter()
    for u,(pair,hidden,age,readings) in frame.items():
        a=live[u]
        require(a.born+age==step,"wrong birth date")
        for (n,values),c in zip(pair,a.strands,strict=True):
            require(c.n==n and tuple(c.values[k] for k in t.layout(n))==values,"wrong inherited material")
        g=t.express(a.strands)
        require(t.reconstruct(g,len(hidden),readings)==hidden,"hidden-state reconstruction")
        for k,v in FOCAL.items():
            totals[t.label(k)]+=any(c.tag.get(k)==v for c in a.strands)
        totals["compare"]+=bool(d.detector(d.pattern(g)))
        totals["aligned"]+=a.aligned
        totals["all_five"]+=a.joint
        totals["both"]+=a.joint and a.aligned
    return dict(step=step,living=len(live),**totals)


def analyze(raw,out,verbose=False):
    # Check all ledger and tape digests against the source replay first.
    births,_=t.read(raw)
    empty=t.Material(0,{},{})
    live={i:Agent(0,[empty,empty],False,0,False) for i in range(1,257)}
    windows=[]
    periods=[]
    n=b=died=total=0
    with (raw/"ledger.csv").open(newline="") as src, (raw/"states.bin").open("rb") as state, \
         (raw/"events.bin").open("rb") as events:
        for record in csv.DictReader(src):
            frame=state.read(int(record["state_bytes"]))
            logs=events.read(int(record["events"])*t.EVENT.size)
            require(sha256(frame).hexdigest()==record["state_sha256"] and
                    sha256(logs).hexdigest()==record["events_sha256"],"changed recording")
            step=int(record["completed"])
            if not step:
                require(not logs,"initial events")
                continue
            counts=Counter()
            for tick,group in groupby(t.EVENT.iter_unpack(logs),key=lambda e:e[0]):
                was=n
                for e in group:
                    u=e[2]
                    if e[5]==1:
                        n-=live.pop(u).aligned
                        died+=1
                        continue
                    require(e[5]==2 and u not in live and (tick,e[3],e[4])==births[u],"invalid birth")
                    b+=1
                    counts["born"]+=1
                    live[u],row=make_child(e,live)
                    if row is None:
                        continue
                    if not n and not was:
                        live[u].ancestry |= 1<<len(periods)
                        periods.append(dict(row,last=0,peak=0,peak_step=0))
                    n+=1
                    total+=1
                    counts["aligned_births"]+=1
                    counts[row["mode"]]+=1
                    counts["any_parent"]+=bool(row["parental"])
                    counts["joint_births"]+=row["joint"]
                    # A favorable strand can be canceled by the unedited partner.
                    if not row["before_pair"]:
                        counts["pair_failed"]+=1
                        counts["single_pair_failed"]+=bool(row["standalone"])
                if n and n>periods[-1]["peak"]:
                    periods[-1].update(peak=n,peak_step=tick+1)
                if was and not n:
                    periods[-1]["last"]=tick
            r=check_snapshot(step,live,frame)
            require(n==r["aligned"] and counts["aligned_births"]==
                    sum(counts[m] for m in ("single","pair","edited")),"alignment census")
            require(counts["pair_failed"]==counts["edited"]+counts["single_pair_failed"]
                    and counts["single_pair_failed"]<=counts["single"],"unedited pair accounting")
            for k in ("born","aligned_births","single","pair","edited","any_parent","joint_births",
                      "pair_failed","single_pair_failed"):
                r[k]=counts[k]
            windows.append(r)
            if verbose:
                print(step,b,n,len(periods),flush=True)
    require(b==len(births)==204175 and died==203923 and len(windows)==28 and
            n==488 and windows[-5]["aligned"]==217 and windows[-1]["both"]==487,"event totals")
    periods[-1]["last"]=72000
    for i,r in enumerate(periods):
        r.update(duration=r["last"]-r["first"]+1,
                 descendants=sum((x.ancestry>>i)&1 for x in live.values()),
                 aligned_descendants=sum((x.ancestry>>i)&1 for x in live.values() if x.aligned))
        require(r["duration"]>=1 and r["first"]<=r["peak_step"]<=r["last"],"invalid period")
    out.mkdir(parents=True)
    write(out/"windows.csv",windows)
    write(out/"periods.csv",periods)
    print("All births",b,"aligned",total,"continuous periods",len(periods),
          "censused agents checked",sum(v["living"] for v in windows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    analyze(args.raw,args.out,True)
