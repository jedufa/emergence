"""Single spontaneous change under five protocols on familiar and prospective field keys."""
import argparse
from collections import Counter
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import tempfile
import sys
import subprocess

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import unedited as u, post, run as r, screen as s
from examples.research.duet.experience.opening import follow,long_analysis
from examples.research.duet.experience.origin_link.trace import require

from examples.research.duet.experience.filters.inheritance.rare import selected
from math import comb

MODES=("intact","undo","relocate","isolated","frozen")
NEW=[4190000019+11909*i for i in range(256)]
META="found matched modified other copy0 copy1 continuous".split()


def fields():
    old=[*selected(),s.SEED,4216032844,4216043781]
    require(len(old)==27 and not set(NEW)&set(old+u.FIELDS),"panel overlap")
    return old+NEW


def simulate(root,jobs):
    keys=fields()
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=r.build.build(Path(work),source=HERE/"first_birth.cpp",customize=post.e.shadow_adapter)
        def one(i):
            path=root/str(i)
            path.mkdir()
            with (path/"windows").open("x") as out,(path/"log").open("x") as log:
                data=" ".join(map(str,[s.SEED,*keys[i::jobs]]))+"\n"
                subprocess.run([exe,path/"prefix",path/"source",path],input=data,text=True,
                               stdout=out,stderr=log,check=True)
            print("finished",i,flush=True)
        list(pool.map(one,range(jobs)))

from examples.research.duet.experience.filters.inheritance import records


def controls():
    old=records.baseline()
    for key in (4216032844,4216043781):
        block=[v[2:] for v in post.a.read(HERE/"dose/windows.csv",["field","mode",*follow.HEADER])
               if int(v[0])==key and v[1]=="base"]
        require(len(block)==4,"overlap")
        old[key,"intact"]=dict(windows=sha256("".join(",".join(row)+"\n" for row in block).encode()).hexdigest())
    return old


def recover(root):
    keys=fields()
    results=[]
    for res,_,xs,logs in records.results(root,keys,MODES,True):
        arm=res["arm"]
        for i,rec in enumerate(logs):
            x=dict(zip(META,map(int,rec),strict=True))
            require(x["other"]+x["copy0"]+x["copy1"]==2*xs[i]["active"]
                    and x["continuous"]<=x["copy1"],"physical count")
            require(x["modified"]==int(arm in ("undo","relocate","isolated"))*x["matched"]
                    and x["matched"]<=x["found"]<=1,"event targeting")
            if i:
                require(all(x[k]==prev[k] for k in META[:3]) and
                        all(not x[k] or prev[k] for k in META[3:]),"lost ancestry returns")
            prev=x
        res.update(x)
        results.append(res)
    return records.ordered(results,keys,MODES)


def contrasts(rows):
    by_key={(int(v["field"]),v["arm"]):int(v["live"])>0 for v in rows}
    for arm,other in (("intact","undo"),("isolated","frozen"),("intact","relocate")):
        wins=sum(by_key[k,arm] and not by_key[k,other] for k in NEW)
        losses=sum(by_key[k,other] and not by_key[k,arm] for k in NEW)
        n=wins+losses
        p=min(1.,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n)
        yield dict(first=arm,second=other,wins=wins,losses=losses,ties=len(NEW)-n,p=p,
                   adjusted=min(1.,3*p),passed=int(3*p<0.05))


def audit(rows):
    keys=fields()
    records.validate(rows,keys,MODES)
    old=controls()
    for x in rows:
        k,arm=int(x["field"]),x["arm"]
        if (k,arm) in old:
            records.check_control(x,old[k,arm])
        require(int(x["other"])+int(x["copy0"])+int(x["copy1"])==2*int(x["live"]) and
                0<=int(x["continuous"])<=int(x["copy1"]) and
                0<=int(x["matched"])<=int(x["found"])<=1 and
                int(x["modified"])==int(arm in ("undo","relocate","isolated"))*int(x["matched"]),
                "event or terminal ancestry")
    for mode in MODES:
        for name,group in (("selected",keys[:24]),("other",keys[24:27]),("fresh",NEW)):
            b=[x for x in rows if x["arm"]==mode and int(x["field"]) in group]
            print(name,mode,len(b),sum(int(x["matched"]) for x in b),sum(int(x["live"])>0 for x in b),
                  sum(int(x["copy1"])>0 for x in b),sum(int(x["copy0"])>0 for x in b))
    return list(contrasts(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--run",action="store_true")
    cli.add_argument("--jobs",type=int,default=5)
    args=cli.parse_args()
    if args.run:
        require(args.raw is not None,"specify --raw")
        simulate(args.raw,args.jobs)
    if args.raw:
        rows=recover(args.raw)
        stats=audit(rows)
        args.out.mkdir()
        s.save(args.out/"episodes.csv",rows)
        s.save(args.out/"contrasts.csv",stats)
    else:
        stats=audit(records.read(args.out/"episodes.csv"))
        with tempfile.TemporaryDirectory() as work:
            fresh=Path(work)/"contrasts.csv"
            s.save(fresh,stats)
            require(fresh.read_bytes()==(args.out/"contrasts.csv").read_bytes(),"test drift")
