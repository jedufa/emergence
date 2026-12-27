"""Paired future fields after a second connection arose at the same address."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import tempfile
import sys
import subprocess

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import streams, records
from examples.research.duet.experience.origin_link.trace import require

ORIGINAL=3940316921
KEYS=[3910000037+11807*i for i in range(128)]
MODES=("intact","undo","frozen","frozen_undo","frozen_third")
HEADER=streams.c.b.follow.HEADER
NAMES=HEADER[HEADER.index("ticks"):]
TOTALS=("decisions","births","altered","point_changes","up_attempts","down_attempts")


def simulate(root,jobs,keys,alt=False):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=streams.r.build.build(Path(work),"alt" if alt else "main",HERE/"later.cpp",
                                  customize=streams.custom)
        def one(i):
            path=root/str(i)
            path.mkdir()
            with (path/"windows").open("x") as out,(path/"log").open("x") as log:
                data=" ".join(map(str,keys[i::jobs]))+"\n"
                subprocess.run([exe,path/"prefix",path/"source",path],input=data,text=True,
                               stdout=out,stderr=log,check=True)
            print("finished",i,flush=True)
        list(pool.map(one,range(jobs)))


def expected(witness):
    v=witness["selected"]
    (x,a),(y,b)=v["donors"]
    args=[v["child"],v["step"]-1,x,y,a,b,v["side"],v["index"],v["old"],v["new"]]
    for width,alleles in v["newborn"]:
        args.extend([width,*alleles])
    return args


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_worker(d,keys,witness):
    require(digest(d/"source")==streams.s.SOURCE and digest(d/"prefix")==streams.r.PREFIX,
            "development hashes")
    require(list(map(int,(d/"log").read_text().split()))==expected(witness),"different newborn")
    rows=iter(csv.reader((d/"windows").read_text().splitlines()))
    development=[[streams.r.PREFIX,*next(rows)] for _ in range(24)]
    require(development==streams.c.b.post.a.read(HERE/"data/development.csv",HEADER),
            "different development")
    start=next(rows)
    require(start[0]=="prefix","birth header")
    prefix=dict(zip(NAMES,map(int,start[1:]),strict=True))
    require(prefix["ticks"]==689 and not prefix["altered"],"birth time")
    results=[]
    for field in keys:
        for i,arm in enumerate(MODES):
            row=next(rows)
            require(row[:2]==[str(field),str(i)],"wrong treatment")
            x=dict(zip(NAMES,map(int,row[2:]),strict=True))
            path=d/f"{field}.{i}"
            require(path.exists()==bool(x["active"] or field==ORIGINAL),"missing frame")
            results.append(dict(field=field,arm=arm,**x,sha256=digest(path) if path.exists() else ""))
    require(next(rows,None) is None,"trailing observations")
    return dict(**prefix,sha256=digest(d/"birth")),results


def recover(root,keys,witness):
    folders=sorted((d for d in root.iterdir() if d.name.isnumeric()),key=lambda d:int(d.name))
    require(bool(folders),"no input")
    cases=[]
    first=None
    for i,d in enumerate(folders):
        prefix,results=read_worker(d,keys[i::len(folders)],witness)
        require(first is None or prefix==first,"birth split")
        first=prefix
        cases.extend(results)
    return first,records.ordered(cases,keys,MODES)


def audit(prefix,rows,witness):
    require(int(prefix["ticks"])==689 and int(prefix["altered"])==0 and len(prefix["sha256"])==64,
            "changed pre-fork observations")
    require([(int(x["field"]),x["arm"]) for x in rows]==
            [(k,m) for k in [ORIGINAL,*KEYS] for m in MODES],"missing cases")
    for x in rows:
        mode=x["arm"]
        field=int(x["field"])
        v={k:int(x[k]) for k in NAMES}
        require(min(v.values())>=0 and 0<v["ticks"]<=13711 and v["active"]<=512 and
                (v["ticks"]==13711 or not v["active"]) and
                2*v["births"]<=v["decisions"]<=512*v["ticks"] and
                (mode=="frozen_third" or not v["altered"]) and
                len(x["sha256"])==64*bool(v["active"] or field==ORIGINAL),"invalid continuation")
        if mode.startswith("frozen"):
            require(not (v["point_changes"] or v["up_attempts"] or v["down_attempts"]),"mutation leak")
        if field==ORIGINAL and mode in ("intact","undo"):
            old=witness["varied" if mode=="intact" else "undo"]
            require(old["end_tick"]==58289+v["ticks"] and old["live"]==v["active"] and
                    old["sha256"]==x["sha256"] and all(old[n]==int(prefix[n])+v[n] for n in TOTALS),
                    "selected result changed")
    groups={m:{int(x["field"]) for x in rows[5:] if x["arm"]==m and int(x["active"])} for m in MODES}
    print("survival", {k:len(v) for k,v in groups.items()})
    for arm,other in (("intact","undo"),("frozen","frozen_undo"),("frozen","frozen_third")):
        wins=len(groups[arm]-groups[other])
        losses=len(groups[other]-groups[arm])
        n=wins+losses
        p=min(1.,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n)
        yield dict(first=arm,second=other,wins=wins,losses=losses,ties=len(KEYS)-n,p=p,
                   adjusted=min(1.,3*p),passed=int(3*p<0.05))


def save(out,raw,witness):
    prefix,rows=recover(raw,[ORIGINAL,*KEYS],witness)
    stats=list(audit(prefix,rows,witness))
    alt=raw/"alternate"
    simulate(alt,1,[ORIGINAL,KEYS[0]],True)
    require((prefix,rows[:10])==recover(alt,[ORIGINAL,KEYS[0]],witness),"alternate mismatch")
    out.mkdir()
    streams.s.save(out/"prefix.csv",[prefix])
    streams.s.save(out/"episodes.csv",rows)
    streams.s.save(out/"contrasts.csv",stats)


def verify(out,witness):
    prefix,=records.read(out/"prefix.csv")
    stats=list(audit(prefix,records.read(out/"episodes.csv"),witness))
    with tempfile.TemporaryDirectory() as work:
        dest=Path(work)/"contrasts.csv"
        streams.s.save(dest,stats)
        require(dest.read_bytes()==(out/"contrasts.csv").read_bytes(),"test drift")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--run",action="store_true")
    cli.add_argument("--jobs",type=int,default=5)
    args=cli.parse_args()
    witness=json.loads((HERE/"alternative/receipt.json").read_text())
    if args.run:
        require(args.raw is not None,"specify --raw")
        simulate(args.raw,args.jobs,[ORIGINAL,*KEYS])
    if args.raw:
        save(args.out,args.raw,witness)
    verify(args.out,witness)
