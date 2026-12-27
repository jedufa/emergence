"""Repeat the challenge in forecast-positive origins and separately any missed survivors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
from pathlib import Path
import tempfile
import sys
import subprocess

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import streams, records, post
from examples.research.duet.experience.origin_link.independent import verify as ref
from examples.research.duet.experience.origin_link.trace import require

DATA=ref.HERE/"data"
MODES=("intact","varied","frozen","frozen_third")
FUTURES=[3920000041+11113*i for i in range(4)]


def selected():
    rows=records.read(DATA/"origins.csv")
    require([int(v["seed"]) for v in rows]==ref.run.SEEDS,"independent panel")
    return {int(v["seed"]):v for v in rows
            if int(v["alive72000"]) or any(int(v[k]) for k in ref.FLAGS)}


def simulate(root,jobs,seeds,alt=False):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=streams.r.build.build(Path(work),"alt" if alt else "main",HERE/"resilience.cpp",
                                  customize=streams.custom)
        def one(key):
            path=root/str(key)
            path.mkdir()
            with (path/"windows").open("x") as out,(path/"log").open("x") as log:
                data=" ".join(map(str,[key,key,*FUTURES]))+"\n"
                subprocess.run([exe,path/"prefix",path/"source",path],input=data,text=True,
                               stdout=out,stderr=log,check=True)
            print("finished",key,flush=True)
        list(pool.map(one,seeds))


def controls():
    window=iter(csv.reader(io.StringIO(ref.audit.join(DATA,ref.HEADER).decode())))
    require(next(window)==ref.HEADER,"reference header")
    wanted=selected()
    baseline={}
    for seed in ref.run.SEEDS:
        xs=ref.restore(window)
        if seed in wanted:
            baseline[seed]=xs
    require(next(window,None) is None,"extra reference")
    hashes={(int(v["seed"]),v["boundary"]):v["sha256"] for v in records.read(DATA/"states.csv")}
    return baseline,hashes


def recover(raw):
    baseline,hashes=controls()
    all_rows=[]
    for seed,refrows in baseline.items():
        path=raw/str(seed)
        require(not (path/"log").read_bytes(),"unexpected log")
        require(sha256((path/"source").read_bytes()).hexdigest()==hashes[seed,"source"],"entry mismatch")
        prefix=sha256((path/"prefix").read_bytes()).hexdigest()
        rows=[[prefix,*v] for v in csv.reader((path/"windows").read_text().splitlines())]
        require(len(rows)==104 and rows[:24]==refrows[:24] and rows[24:28]==refrows[-4:],
                "different original development or intact challenge")
        for i,field in enumerate([seed,*FUTURES]):
            for j,mode in enumerate(MODES):
                pos=24+16*i+4*j
                for part,row in enumerate(rows[pos:pos+4],1):
                    all_rows.append([str(field),mode,*row])
                frame=path/f"{field}.{j}"
                if i==0 and j==0:
                    require((sha256(frame.read_bytes()).hexdigest() if frame.is_file() else "")
                            ==hashes.get((seed,"end"),""),"intact terminal state")
    return all_rows


def derive(rows,raw=None,terminal=None):
    baseline,hashes=controls()
    rows=iter(rows)
    outcomes=[]
    for seed,refrows in baseline.items():
        for i,field in enumerate([seed,*FUTURES]):
            for j,mode in enumerate(MODES):
                part=[next(rows) for _ in range(4)]
                require(all(x[:2]==[str(field),mode] for x in part),"panel identity")
                chunk=[x[2:] for x in part]
                require(i or j or chunk==refrows[-4:],"intact mismatch")
                phase="third" if mode=="frozen_third" else "hard"
                spec=ref.follow.SOLO[:24]+[(phase,n) for n in range(1,5)]
                table=ref.long_analysis.validate(seed,"S2400",refrows[:24]+chunk,spec=spec)
                xs=[table[phase,n] for n in range(1,5)]
                v=xs[-1]
                end=v["start"]+v["ticks"]
                res=dict(seed=seed,field=field,arm=mode,point_mask=2049+i if j==1 else 0,
                         end_tick=end,live=v["active"])
                for name in ("decisions","births","altered","point_changes","up_attempts","down_attempts"):
                    res[name]=sum(x[name] for x in xs)
                require(j==3 or not res["altered"],"scoring intervention")
                require(j<2 or not (res["up_attempts"] or res["down_attempts"] or res["point_changes"]),
                        "mutation on frozen path")
                if raw:
                    p=raw/str(seed)/f"{field}.{j}"
                    require(p.is_file()==bool(v["active"]),"state mismatch")
                    digest=sha256(p.read_bytes()).hexdigest() if v["active"] else ""
                else:
                    digest=terminal[seed,field,mode]
                require(len(digest)==64*bool(v["active"]),"terminal identity")
                require(i or j or digest==hashes.get((seed,"end"),""),"original digest")
                outcomes.append(dict(**res,sha256=digest))
    require(next(rows,None) is None,"trailing data")
    return outcomes


def summarize(outcomes):
    by_key={(v["seed"],v["field"],v["arm"]):v["live"]>0 for v in outcomes}
    for seed,info in selected().items():
        a,b=[int(info[k]) for k in ref.FLAGS]
        row=dict(seed=seed,group="flag" if a or b else "miss",pattern=a,response=b,
                 carriers=info["carriers"],entrants=info["alive57600"])
        for arm in MODES:
            row[arm]=int(by_key[seed,seed,arm])
            row[arm+"_new"]=sum(by_key[seed,f,arm] for f in FUTURES)
            if arm!="intact":
                for m,n,suffix in ((arm,"intact","wins"),("intact",arm,"losses")):
                    row[f"{arm}_{suffix}"]=sum(by_key[seed,f,m] and not by_key[seed,f,n] for f in FUTURES)
        require(row["intact"]==bool(int(info["alive72000"])),"reference survival")
        yield row


def save(out,raw):
    rows=recover(raw)
    episodes=derive(rows,raw)
    first=next(iter(selected()))
    alt=raw/"alternate"
    simulate(alt,1,[first],True)
    p,q=raw/str(first),alt/str(first)
    require({x.name for x in p.iterdir()}=={x.name for x in q.iterdir()} and
            all(x.read_bytes()==(q/x.name).read_bytes() for x in p.iterdir()),"changed alternate")
    out.mkdir()
    for i,start in enumerate(range(0,len(rows),650)):
        (out/f"windows_{i}.csv").write_bytes(ref.audit.encode(
            ["field","arm_name",*ref.HEADER],rows[start:start+650]))
    streams.s.save(out/"episodes.csv",episodes)
    streams.s.save(out/"origins.csv",list(summarize(episodes)))
    print("verified alternate replay",first)


def verify(out):
    rows=[]
    for path in sorted(out.glob("windows_*.csv"),key=lambda x:int(x.stem.split("_")[1])):
        with path.open(newline="") as src:
            reader=csv.reader(src)
            require(next(reader)==["field","arm_name",*ref.HEADER],"window header")
            rows.extend(reader)
    terminal={(int(x["seed"]),int(x["field"]),x["arm"]):x["sha256"]
              for x in records.read(out/"episodes.csv")}
    episodes=derive(rows,terminal=terminal)
    origins=list(summarize(episodes))
    with tempfile.TemporaryDirectory() as work:
        for name,table in (("episodes",episodes),("origins",origins)):
            dest=Path(work)/f"{name}.csv"
            streams.s.save(dest,table)
            require(dest.read_bytes()==(out/dest.name).read_bytes(),"changed summary")
    for group in ("flag","miss"):
        cohort=[x for x in origins if x["group"]==group]
        print(group,len(cohort),"origins")
        for arm in MODES:
            print(arm,"original",sum(x[arm] for x in cohort),"new",sum(x[arm+"_new"] for x in cohort),
                  "all four",sum(x[arm+"_new"]==4 for x in cohort))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--run",action="store_true")
    cli.add_argument("--jobs",type=int,default=6)
    args=cli.parse_args()
    if args.run:
        require(args.raw is not None,"specify --raw")
        simulate(args.raw,args.jobs,list(selected()))
    if args.raw:
        save(args.out,args.raw)
    verify(args.out)
