"""Look for exactly aligned energy comparisons at both censuses, including failed populations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile
import time
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.opening import long_analysis, follow
from examples.research.duet.experience.origin_link import difference as diff, trace as t
from examples.research.duet.experience.origin_link.trace import SEED, require, write, sign

SOURCE=(SEED,"S2400")
KEYS=[(s,n) for s in follow.SEEDS for n in follow.ARMS]


def inputs(panel):
    cases={}
    with panel.open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==follow.HEADER,"opening panel header")
        for key in KEYS:
            rows=[next(reader,[]) for _ in follow.SPEC]
            table=long_analysis.validate(*key,rows)
            pair=table["source",24],table["hard",4]
            selected=any(item["deep"] for item in pair)
            original=[row for slot,row in zip(follow.SPEC,rows,strict=True) if slot in follow.SOLO]
            cases[key]=(selected,pair,original)
        require(not next(reader,None),"trailing opening records")
    return cases


def name(key):
    return str(key[0])+"_"+key[1]


def generate(panel,out,jobs=1):
    cases=inputs(panel)
    keys=[key for key,(pick,_,_) in cases.items() if pick]
    print(f"{len(keys)} scheduled replays",flush=True)
    require(SOURCE in keys and jobs>0,"source missing or invalid concurrency")
    out.mkdir(parents=True)
    started=time.monotonic()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=follow.build(Path(work))
        def task(key):
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                rows,steps=follow.one(exe,key,folder,solo=True)
                require(rows==cases[key][2] and len(steps)==29,"intact replay observations")
                ends=[int(row.split()[0]) for row in steps]
                require(all(x<y for x,y in zip(ends,ends[1:])) and
                        ends[-1]==(folder/"states.bin").stat().st_size,"state spool")
                output=out/name(key)
                output.mkdir()
                with (output/"replay.csv").open("x",newline="") as dst:
                    csv.writer(dst,lineterminator="\n").writerows([follow.HEADER,*rows])
                with (folder/"states.bin").open("rb") as src:
                    for part,label in ((24,"source"),(28,"end")):
                        src.seek(ends[part-1])
                        b=src.read(ends[part]-ends[part-1])
                        (output/(label+".z")).write_bytes(zlib.compress(b))
            return key
        for i,k in enumerate(pool.map(task,keys),1):
            print(f"{i}/{len(keys)} {name(k)} in {time.monotonic()-started:.1f}s",flush=True)


def deep(g,n):
    distance=[]
    for i in range(n):
        best=int(g["input",i]!=0)
        for j in range(i):
            if g["edge",i,j] and distance[j]:
                best=max(best,1+distance[j])
        if best>=3 and len({g["motor",i,k] for k in range(7)})>1:
            return 1
        distance.append(best)
    return 0


def compare(g,triple):
    i,j,k=triple
    if any(g["edge",u,v] for u in triple for v in range(u) if v not in triple):
        return 0
    sig=tuple(sign(g["input",r]) for r in triple)+tuple(
        sign(g["edge",x,y]) for x,y in ((j,i),(k,j),(k,i)))
    q=diff.detector(sig)
    return q if q*(g["motor",k,0]-g["motor",k,5])>0 else 0


def survey(raw,ref):
    agents=t.snapshot(raw)
    require(len(agents)==ref["active"],"active census")
    fixed=union=depth=width=0
    triples={}
    for u,(pair,state,age,readings) in agents.items():
        n=len(state)
        g=t.express([t.Material(w,dict(zip(t.layout(w),v,strict=True)),{}) for w,v in pair])
        require(t.reconstruct(g,n,readings)==state,"working memory")
        width+=n
        is_deep=deep(g,n)
        depth+=is_deep
        hit=False
        for triple in combinations(range(n),3):
            q=compare(g,triple)
            if not q:
                continue
            require(is_deep and state[triple[2]]==q*(
                t.clip(readings[2] if age>=3 else 0,1023)-t.clip(readings[1] if age>=2 else 0,1023)),
                "failed detector check")
            hit=True
            fixed+=triple==(0,1,2)
            tag=(*triple,q)
            triples[tag]=triples.get(tag,0)+1
        union+=hit
    require(width==ref["power"] and depth==ref["deep"],"width or structural reach")
    return fixed,union,triples


def analyze(panel,root,shared,out):
    inputs_by_key=inputs(panel)
    require({x.name for x in root.iterdir()}=={name(k) for k,(b,_,_) in inputs_by_key.items() if b},
            "incorrect replay selection")
    require(sha256((shared/"ledger.csv").read_bytes()).hexdigest()==
            json.loads((HERE.parent/"opening/shared.json").read_text())["files"]["ledger.csv"],
            "discovery record changed")
    with (shared/"ledger.csv").open() as src:
        ledger=list(csv.DictReader(src))
    records=[]
    patterns=[]
    for key,(rerun,pair,original) in inputs_by_key.items():
        s,arm=key
        folder=root/name(key)
        if rerun:
            with (folder/"replay.csv").open(newline="") as src:
                require(list(csv.reader(src))==[follow.HEADER,*original],"different replay")
        for part,label,v in zip((24,28),("source","end"),pair,strict=True):
            fixed=union=0
            active=v["active"]
            if rerun:
                raw=zlib.decompress((folder/(label+".z")).read_bytes())
                if key==SOURCE:
                    require(sha256(raw).hexdigest()==ledger[part]["state_sha256"],"different discovery state")
                fixed,union,counts=survey(raw,v)
                for (i,j,k,q),n in sorted(counts.items()):
                    patterns.append(dict(seed=s,arm=arm,at=label,i=i,j=j,k=k,orientation=q,
                                         count=n,active=active))
            require(0<=fixed<=union<=v["deep"],"comparison count")
            records.append(dict(seed=s,arm=arm,at=label,discovery=int(key==SOURCE),replayed=int(rerun),
                                survivors=pair[1]["active"],living=active,deep=v["deep"],fixed=fixed,any=union,
                                fixed_fraction=fixed/active if active else None,
                                any_fraction=union/active if active else None))
    groups=[]
    for label in ("source","end"):
        for arm in (*follow.ARMS,"all","outside_seed"):
            g=[v for v in records if v["at"]==label and
               (v["arm"]==arm or arm=="all" or arm=="outside_seed" and v["seed"]!=SEED)]
            for k in ("fixed","any"):
                for predicate in ("present","majority"):
                    hits=[r for r in g if r[k]>0 and (predicate=="present" or 2*r[k]>r["living"])]
                    groups.append(dict(at=label,arm=arm,detector=k,criterion=predicate,total=len(g),
                                living=sum(r["living"]>0 for r in g),worlds=len(hits),
                                origins=len({r["seed"] for r in hits}),
                                survives=sum(r["survivors"]>0 for r in hits),
                                fails=sum(not r["survivors"] for r in hits)))
    out.mkdir(parents=True)
    write(out/"censuses.csv",records)
    write(out/"groups.csv",groups)
    write(out/"triples.csv",patterns)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("shared",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=1)
    args=cli.parse_args()
    generate(args.panel,args.out/"cases",args.jobs)
    analyze(args.panel,args.out/"cases",args.shared,args.out/"res")
