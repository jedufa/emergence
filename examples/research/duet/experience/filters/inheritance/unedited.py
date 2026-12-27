"""Conditional survival of the unchanged rank-7 population across 512 future keys."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import csv
from pathlib import Path
import tempfile
import subprocess
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import post
from examples.research.duet.experience.opening import follow, long_analysis
from examples.research.duet.experience.origin_link.trace import require

r,s=post.r,post.s
FIELDS=[4200000007+10853*i for i in range(512)]
ARMS=("intact","third","frozen","both")


def simulate(root,jobs,keys,alt=False):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=r.build.build(Path(work),"alt" if alt else "main",HERE/"unedited.cpp",
                          customize=post.e.shadow_adapter)
        def one(i):
            path=root/str(i)
            path.mkdir()
            with (path/"windows").open("x") as out:
                data=" ".join(map(str,[s.SEED,*keys[i::jobs]]))+"\n"
                subprocess.run([exe,path/"prefix",path/"source",path],input=data,text=True,stdout=out,check=True)
            print("finished",i,flush=True)
        list(pool.map(one,range(jobs)))


def recover(root,keys):
    dev=post.a.read(HERE/"data/development.csv",follow.HEADER)
    with (HERE/"data/windows.csv").open(newline="") as src:
        base=[[v[k] for k in follow.HEADER] for v in csv.DictReader(src)
              if v["mode"]=="base" and int(v["field"])==s.SEED]
    result={}
    folders=sorted((d for d in root.iterdir() if d.name.isnumeric()),key=lambda d:int(d.name))
    for ix,d in enumerate(folders):
        require(sha256((d/"source").read_bytes()).hexdigest()==s.SOURCE and
                sha256((d/"prefix").read_bytes()).hexdigest()==r.PREFIX,"history identity")
        w=iter(csv.reader((d/"windows").read_text().splitlines()))
        require([[r.PREFIX,*next(w)] for j in range(24)]==dev,"development")
        for key in keys[ix::len(folders)]:
            for m,arm in enumerate(ARMS):
                phase="third" if m%2 else "hard"
                rows=[[r.PREFIX,*next(w)] for j in range(4)]
                spec=follow.SOLO[:24]+[(phase,i) for i in range(1,5)]
                table=long_analysis.validate(s.SEED,"S2400",dev+rows,spec=spec)
                if key==s.SEED and not m:
                    require(rows==base,"original field")
                xs=[table[phase,i] for i in range(1,5)]
                v=xs[-1]
                end=v["start"]+v["ticks"]
                res=dict(field=key,arm=arm,end_tick=end,live=v["active"])
                for name in ("decisions","births","altered","point_changes","up_attempts","down_attempts"):
                    res[name]=sum(x[name] for x in xs)
                if m>=2:
                    require(not res["point_changes"]+res["up_attempts"]+res["down_attempts"],"mutation")
                p=d/f"{key}.{m}"
                require(p.is_file()==bool(v["active"]),"snapshot")
                snap=post.frame(p,v["active"],end)[0] if v["active"] else {}
                for k in ("older","curve","gap","rise","fall","gap_rise","sha256"):
                    res[k]=snap.get(k,0 if k!="sha256" else "")
                res["windows"]=sha256("".join(",".join(row)+"\n" for row in rows).encode()).hexdigest()
                result[key,arm]=res
        require(next(w,None) is None,"trailing observations")
    return [result[key,arm] for key in keys for arm in ARMS]


def verify(rows):
    require([(int(x["field"]),x["arm"]) for x in rows]==[(k,m) for k in [s.SEED,*FIELDS] for m in ARMS],
            "missing conditional history")
    for x in rows:
        v={k:int(n) for k,n in x.items() if k not in ("arm","sha256","windows")}
        require(min(v.values())>=0 and 57600<v["end_tick"]<=72000 and v["live"]<=512 and
                (v["end_tick"]==72000 or not v["live"]) and bool(v["live"])==bool(x["sha256"])
                and len(x["windows"])==64 and v["altered"]<=v["decisions"] and
                2*v["births"]<=v["decisions"]<=512*(v["end_tick"]-57600),"accounting")
        require(all(v[k]<=v["live"] for k in ("older","curve","gap","rise","fall","gap_rise")) and
                v["gap_rise"]<=min(v["gap"],v["rise"]),"filters")
        require((x["arm"] not in ("both","frozen") or not v["point_changes"]+v["up_attempts"]+v["down_attempts"])
                and (x["arm"] in ("both","third") or not v["altered"]),"control")
    for m in ARMS:
        b=[x for x in rows[4:] if x["arm"]==m]
        print(m,len(b),sum(int(x["live"])>0 for x in b),sum(int(x["births"]) for x in b),
              sum(int(x["decisions"]) for x in b))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    cli.add_argument("--run",action="store_true")
    args=cli.parse_args()
    if args.raw:
        if args.run:
            simulate(args.raw,args.jobs,[s.SEED,*FIELDS])
        rows=recover(args.raw,[s.SEED,*FIELDS])
        verify(rows)
        key=next((x["field"] for x in rows[4:] if x["arm"]=="intact" and x["live"]),FIELDS[0])
        alt=args.raw/"alternate"
        simulate(alt,1,[key],True)
        require(recover(alt,[key])==[x for x in rows if x["field"]==key],"alternate")
        s.save(args.out,rows)
        print("Alternate replay matched",key)
    else:
        with args.out.open(newline="") as f:
            verify(list(csv.DictReader(f)))
