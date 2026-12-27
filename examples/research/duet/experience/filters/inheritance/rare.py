"""Ancestry census on every ordinary unedited success, including matched sensitivity controls."""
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

MODES=("intact","zero3","zero4","swap","late_stop")
META="field mode part checked family3 family4 family10 copies3 copies4 copies10".split()


def selected():
    with (HERE/"data/unedited.csv").open(newline="") as src:
        rows=list(csv.DictReader(src))
    u.verify(rows)
    return {int(v["field"]):v for v in rows[4:] if v["arm"]=="intact" and int(v["live"])}


def simulate(root,jobs):
    keys=list(selected())
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=r.build.build(Path(work),source=HERE/"rare.cpp",customize=post.e.shadow_adapter)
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


def membership(raw):
    labels={}
    counts=Counter()
    for uid,(pair,h,age,hist) in s.a.census(raw,57600,512).items():
        units=s.a.unroll(s.expressed(pair),len(h),hist)
        labels[uid]=0
        if any(z.gain and z.oriented in (s.a.OLDER,s.a.CURVE) for z in units):
            labels[uid]=1
            if (len(units)>3 and units[2].gain and units[2].oriented==s.a.RISE and
                    units[3].gain and units[3].oriented in (s.a.CURVE,s.a.OLDER)):
                labels[uid]=3 if units[3].oriented==s.a.OLDER else 2
        counts[labels[uid]]+=1
    require(counts=={0:502,1:6,2:1,3:3} and
            {i for i in labels if labels[i]==3}=={171077,171197,171444} and
            {i for i in labels if labels[i]==2}=={171390} and
            {i for i in labels if labels[i]==1}=={171227,171262,170452,170300,171311,171313},
            "entry sets")
    return labels


def recover(root,out):
    out.mkdir()
    labels=membership((root/"0/source").read_bytes())
    raw=selected()
    results=[]
    branches=[]
    origins=[]
    for res,rows,xs,logs in records.results(root,list(raw),MODES,True):
        key,arm=res["field"],res["arm"]
        if arm=="intact":
            records.check_control(res,raw[key])
            first=rows[0]
        if arm=="late_stop":
            require(rows[0]==first and all(not x["up_attempts"]+x["down_attempts"]+x["point_changes"]
                                          for x in xs[1:]),"late stop")
        for i,(v,rec) in enumerate(zip(xs,logs,strict=True),1):
            t=dict(zip(META[3:],map(int,rec[:7]),strict=True))
            require(t["checked"]==2*sum(x["births"] for x in xs[:i]),"transmission checks")
            copies=Counter()
            for item in rec[7:]:
                root_id,n=map(int,item.split(":"))
                uid,side=divmod(root_id,2)
                copies[labels[uid]]+=n
                origins.append(dict(field=key,arm=arm,part=i,uid=uid,side=side,entry=labels[uid],copies=n))
            require(sum(copies.values())==v["active"]*2 and t["copies3"]==copies[3] and
                    t["copies4"]==copies[3]+copies[2] and t["copies10"]==sum(copies.values())-copies[0],
                    "copy totals")
            branches.append(dict(field=key,arm=arm,part=i,live=v["active"],**t))
        res.update(t)
        results.append(res)
    s.save(out/"episodes.csv",records.ordered(results,list(raw),MODES))
    for name,rows in [("traces",branches),("origins",origins)]:
        s.save(out/(name+".csv"),sorted(rows,key=lambda x:(x["field"],x["arm"],x["part"],x.get("uid",0),x.get("side",0))))


def audit(out):
    old=selected()
    rows=records.read(out/"episodes.csv")
    records.validate(rows,list(old),MODES)
    ancestry=Counter()
    for x in records.read(out/"origins.csv"):
        key=x["field"],x["arm"],x["part"]
        ancestry[key]+=int(x["copies"])
    seen=set()
    traces=records.read(out/"traces.csv")
    for x in traces:
        k=x["field"],x["arm"],x["part"]
        n=int(x["live"])
        require(k not in seen and ancestry[k]==2*n and
                0<=int(x["family3"])<=int(x["family4"])<=int(x["family10"])<=n and
                0<=int(x["copies3"])<=int(x["copies4"])<=int(x["copies10"])<=2*n,"ancestry")
        seen.add(k)
    require(len(seen)==480,"coverage")
    for x in rows:
        if x["arm"]=="intact":
            records.check_control(x,old[int(x["field"])])
        require(int(x["checked"])==2*int(x["births"]),"transmissions")
    for mode in MODES:
        b=[x for x in rows if x["arm"]==mode]
        print(mode,sum(int(x["live"])>0 for x in b),sum(int(x["copies10"]) for x in b))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--run",action="store_true")
    cli.add_argument("--jobs",type=int,default=4)
    args=cli.parse_args()
    if args.run:
        require(args.raw is not None,"specify --raw")
        simulate(args.raw,args.jobs)
    if args.raw:
        recover(args.raw,args.out)
    audit(args.out)
