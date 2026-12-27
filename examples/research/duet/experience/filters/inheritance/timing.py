"""Future food switches at five dates in two unassisted recoveries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import tempfile
import sys
import subprocess

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import streams, records
from examples.research.duet.experience.origin_link.trace import require

ORIGINS=(4200141096,3940316921)
DATES=(58500,59400,61200,64800,68400)
KEYS=[3900000043+10211*i for i in range(24)]
MODES=("intact","frozen","frozen_third")
HEADER=streams.c.b.follow.HEADER
NAMES=HEADER[HEADER.index("ticks"):]


def simulate(root,jobs,keys,alt=False):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=streams.r.build.build(Path(work),"alt" if alt else "main",HERE/"timing.cpp",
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


def timelines():
    census={}
    for origin,sub,step in zip(ORIGINS,("history","alternative"),("tick","step"),strict=True):
        for x in records.read(HERE/sub/"timeline.csv"):
            census[origin,int(x[step])]=int(x["live"])
    return census


def schedule(keys):
    for origin in ORIGINS:
        for tick in DATES:
            for field in keys:
                for arm in (MODES if field else MODES[:1]):
                    yield origin,tick,field or origin,arm


def read_worker(d,keys):
    require(not (d/"log").read_bytes() and
            sha256((d/"source").read_bytes()).hexdigest()==streams.s.SOURCE and
            sha256((d/"prefix").read_bytes()).hexdigest()==streams.r.PREFIX,"history identity")
    rows=iter(csv.reader((d/"windows").read_text().splitlines()))
    development=[[streams.r.PREFIX,*next(rows)] for _ in range(24)]
    require(development==streams.c.b.post.a.read(HERE/"data/development.csv",HEADER),
            "different development")
    for origin,tick,field,mode in schedule(keys):
        raw=next(rows)
        i=MODES.index(mode)
        require(tuple(map(int,raw[:2]+raw[3:5]))==(origin,tick,field,i),"wrong assignment")
        x=dict(zip(NAMES,map(int,raw[5:]),strict=True))
        before=d/f"{origin}.{tick}"
        out=d/f"{origin}.{tick}.{field}.{i}"
        require(out.exists()==bool(x["active"]),"terminal frame missing")
        yield (origin,tick,field,mode),dict(origin=origin,tick=tick,field=field,arm=mode,
            initial=int(raw[2]),before=sha256(before.read_bytes()).hexdigest(),**x,
            sha256=sha256(out.read_bytes()).hexdigest() if out.exists() else "")
    require(next(rows,None) is None,"trailing observations")


def recover(root,keys):
    folders=sorted((d for d in root.iterdir() if d.name.isnumeric()),key=lambda d:int(d.name))
    require(bool(folders),"no input")
    cases={}
    for i,d in enumerate(folders):
        for k,row in read_worker(d,keys[i::len(folders)]):
            require(k not in cases,"duplicate")
            cases[k]=row
    return [cases[k] for k in schedule(keys)]


def audit(rows):
    live=timelines()
    expected={ORIGINS[0]:records.baseline()[ORIGINS[0],"intact"]["sha256"],
              ORIGINS[1]:next(x["sha256"] for x in records.read(HERE/"streams/episodes_3.csv")
                              if int(x["field"])==ORIGINS[1] and x["arm"]=="varied")}
    winners={(o,t,m):set() for o in ORIGINS for t in DATES for m in MODES}
    entry={}
    for x,k in zip(rows,schedule([0,*KEYS]),strict=True):
        o,t,f,m=k
        require((int(x["origin"]),int(x["tick"]),int(x["field"]),x["arm"])==k,"panel order")
        entry.setdefault((o,t),x["before"])
        require(int(x["initial"])==live[o,t] and x["before"]==entry[o,t] and len(x["before"])==64,
                "inconsistent fork")
        v={name:int(x[name]) for name in NAMES}
        require(min(v.values())>=0 and 0<v["ticks"]<=72000-t and v["active"]<=512 and
                (v["ticks"]==72000-t or not v["active"]) and
                2*v["births"]<=v["decisions"]<=512*v["ticks"] and
                (m=="frozen_third" or not v["altered"]) and
                len(x["sha256"])==64*bool(v["active"]),"invalid continuation")
        if m!="intact":
            require(not (v["point_changes"] or v["up_attempts"] or v["down_attempts"]),"mutation leak")
        if o==f:
            require(v["active"]==live[o,72000] and x["sha256"]==expected[o],"factual endpoint changed")
        elif v["active"]:
            winners[o,t,m].add(f)
    for o in ORIGINS:
        for t in DATES:
            a,b,c=(winners[o,t,m] for m in MODES)
            yield dict(origin=o,tick=t,initial=live[o,t],intact=len(a),frozen=len(b),third=len(c),
                       intact_only=len(a-b),frozen_only=len(b-a),frozen_over_third=len(b-c),
                       third_over_frozen=len(c-b))


def save(out,raw):
    rows=recover(raw,[0,*KEYS])
    stats=list(audit(rows))
    alt=raw/"alternate"
    simulate(alt,1,[0,KEYS[0]],True)
    check=[x for x in rows if x["field"] in (x["origin"],KEYS[0])]
    require(check==recover(alt,[0,KEYS[0]]),"alternate mismatch")
    out.mkdir()
    streams.s.save(out/"episodes.csv",rows)
    streams.s.save(out/"summary.csv",stats)


def verify(out):
    stats=list(audit(records.read(out/"episodes.csv")))
    with tempfile.TemporaryDirectory() as work:
        dest=Path(work)/"summary.csv"
        streams.s.save(dest,stats)
        require(dest.read_bytes()==(out/"summary.csv").read_bytes(),"summary drift")
        print(dest.read_text().strip())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--run",action="store_true")
    cli.add_argument("--jobs",type=int,default=6)
    args=cli.parse_args()
    if args.run:
        require(args.raw is not None,"specify --raw")
        simulate(args.raw,args.jobs,[0,*KEYS])
    if args.raw:
        save(args.out,args.raw)
    verify(args.out)
