"""Follow genealogical and physical descent across the two partial-introduction panels."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import csv
from pathlib import Path
import tempfile
import argparse
import subprocess
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import post, followup as f
from examples.research.duet.experience.opening import follow
from examples.research.duet.experience.origin_link.trace import require

r,s=f.r,f.s
EXTRA=[4219000039+10333*i for i in range(8)]
SELECT={(4216032844,"I64"),(4216043781,"n64")}
COLUMNS="part live genealogy copies changed residual last_family last_copy last_changed".split()


def customize(cu,level,opening,alt):
    post.e.shadow_adapter(cu,level,opening,alt)
    parent=opening.parent/"filters/inheritance/shadow.cpp"
    parent.write_text(r.build.replace(parent,parent.read_text(),"int main(int argc,","int parallel_main(int argc,"))


def cases(i,jobs):
    return [(v,m) for v in f.FIELDS[i::jobs] for m in ("I64","n64")]


def simulate(root,jobs):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=r.build.build(Path(work),source=HERE/"detour.cpp",customize=customize)
        def one(i):
            path=root/str(i)
            path.mkdir()
            with (path/"input").open("x") as o:
                print(s.SEED,file=o)
                for key,m in cases(i,jobs):
                    changes=f.plan(key)[m]
                    print(key,m,len(changes),int((key,m) in SELECT),file=o)
                    for v in changes:
                        print(*v,file=o)
            with (path/"input").open() as src,(path/"windows").open("x") as out,(path/"log").open("x") as log:
                subprocess.run([exe,path/"prefix",path/"source",path],stdin=src,stdout=out,stderr=log,check=True)
            print("finished",i,flush=True)
        list(pool.map(one,range(jobs)))

def branches(key,m):
    extra=(key,m) in SELECT
    for field in [key]+(EXTRA if extra else []):
        for arm in (range(3) if extra else [0]):
            yield field,arm


def readback(path,out):
    out.mkdir()
    raw_windows,events=[],[]
    dev=f.a.read(HERE/"data/development.csv",follow.HEADER)
    with (HERE/"dose/windows.csv").open(newline="") as src:
        dose={(int(x["field"]),x["mode"],int(x["part"])):[x[k] for k in follow.HEADER]
              for x in csv.DictReader(src)}
    dirs=sorted((d for d in path.iterdir() if d.name.isnumeric()),key=lambda d:int(d.name))
    for ix,d in enumerate(dirs):
        require(sha256((d/"source").read_bytes()).hexdigest()==s.SOURCE and
                sha256((d/"prefix").read_bytes()).hexdigest()==r.PREFIX,"history identity")
        w=iter(csv.reader((d/"windows").read_text().splitlines()))
        log=iter(csv.reader((d/"log").read_text().splitlines()))
        require([[r.PREFIX,*next(w)] for j in range(24)]==dev,"development")
        for key,m in cases(ix,len(dirs)):
            name=f"{key}.{m}"
            def take(label,j,field,arm):
                row=[r.PREFIX,*next(w)]
                rec=next(log)
                require(len(rec)==10 and rec[:2]==[label,str(j)],"log order")
                z=dict(zip(COLUMNS,map(int,rec[1:]),strict=True))
                v=dict(zip(follow.HEADER,row,strict=True))
                require(int(v["active"])==z["live"] and j==int(v["part"]),"population")
                if key==field and arm==0:
                    require(row==dose[key,m,j],"changed history")
                snap,_=post.frame(d/f"{label}.{j}",z["live"],int(v["start"])+int(v["ticks"]))
                events.append(dict(field=key,mode=m,next=field,arm=arm,**z,
                                   **{k:b for k,b in snap.items() if k!="live"}))
                raw_windows.append([key,m,field,arm,*row])
            take(name,1,key,0)
            for field,arm in branches(key,m):
                for part in (2,3,4):
                    take(f"{name}.{field}.{arm}",part,field,arm)
        require(next(w,None) is None and next(log,None) is None,"trailing observation")
    r.save(out/"windows.csv",["field","mode","next","branch",*follow.HEADER],sorted(raw_windows))
    s.save(out/"censuses.csv",sorted(events,key=lambda x:(x["field"],x["mode"],x["next"],x["arm"],x["part"])))
    audit(out,True)


def audit(out,save=False):
    with (out/"censuses.csv").open(newline="") as src:
        ledger=list(csv.DictReader(src))
    windows=f.a.read(out/"windows.csv",["field","mode","next","branch",*follow.HEADER])
    require(len(ledger)==len(windows)==252,"panel size")
    events={}
    for v in ledger:
        idx=(int(v["field"]),v["mode"],int(v["next"]),int(v["arm"]),int(v["part"]))
        require(idx not in events,"duplicate census")
        events[idx]=v
    stored={}
    for key,m,field,arm,*row in windows:
        c=dict(zip(follow.HEADER,row,strict=True))
        idx=(int(key),m,int(field),int(arm),int(c["part"]))
        require(idx not in stored and c["active"]==events[idx]["live"],"row identity")
        stored[idx]=c
    rows=[]
    for key,m in cases(0,1):
        for field,arm in branches(key,m):
            keys=[(key,m,key,0,1)]+[(key,m,field,arm,p) for p in (2,3,4)]
            old=[0,0,0]
            elapsed=57600
            for k in keys:
                z=events[k]
                row=stored[k]
                counts=[int(z[v]) for v in ("genealogy","copies","changed")]
                loss=[int(z[v]) for v in ("last_family","last_copy","last_changed")]
                require(int(row["start"])==elapsed,"time")
                elapsed+=int(row["ticks"])
                require(elapsed==int(z["tick"]) and int(z["live"])>=counts[0]
                        and 2*counts[0]>=counts[1]>=counts[2]>=int(z["residual"])>=0,"descent")
                for c,p,t in zip(counts,old,loss):
                    require((t==0 and c>0) or (57600<t<=elapsed and c==0),"loss time")
                    require(not p or p==t,"return after loss")
                old=loss
                if k[-1]>1:
                    require(row["phase"]==("third" if arm==1 else "hard"),"arm")
                    if arm==2:
                        require(not any(int(row[j]) for j in ("up_attempts","down_attempts","point_changes")),
                                "unexpected mutation")
            first=events[keys[0]]
            end=events[keys[-1]]
            result=dict(field=key,mode=m,next=field,arm=("intact","third","frozen")[arm],
                        at_fork=first["live"],end=end["live"],end_tick=end["tick"],
                        births=sum(int(stored[k]["births"]) for k in keys),
                        altered=sum(int(stored[k]["altered"]) for k in keys))
            for name in (*COLUMNS[2:],"older","gap","rise","fall","curve","gap_rise"):
                result[name]=end[name]
            rows.append(result)
    require(len(rows)==76,"case count")
    if save:
        s.save(out/"episodes.csv",rows)
    else:
        with tempfile.TemporaryDirectory() as work:
            fresh=Path(work)/"episodes.csv"
            s.save(fresh,rows)
            require(fresh.read_bytes()==(out/"episodes.csv").read_bytes(),"summary drift")
    for key,m in sorted(SELECT):
        for arm in ("intact","third","frozen"):
            b=[x for x in rows if (x["field"],x["mode"],x["arm"])==(key,m,arm)]
            print(key,m,arm,sum(int(x["end"])>0 for x in b),len(b))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--run",action="store_true")
    args=cli.parse_args()
    if args.run:
        require(args.raw is not None,"specify --raw for simulation")
        simulate(args.raw,args.jobs)
    if args.raw:
        readback(args.raw,args.out)
    else:
        audit(args.out)
