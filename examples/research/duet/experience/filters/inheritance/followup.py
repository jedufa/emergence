"""New field dose series and polarity controls from the stored entry inventory."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import analyze as a,run as r,screen as s
from examples.research.duet.experience.opening import follow
from examples.research.duet.experience.origin_link.trace import require

FIELDS=[4216000033+10937*i for i in range(12)]
COUNTS=(1,4,16,64,191)
DOSE=["base",*[f"n{n}" for n in COUNTS],"all","I64","R64","silent64","correct44","raw44"]
OTHER=[4217000037+10891*i for i in range(3)]
POLARITY=("base","I","R","IR")


def order(key,uid):
    return sha256(f"{key}:{uid}".encode("ascii")).digest(),uid


def plan(key):
    edits=r.edits()
    with (HERE/"data/entry.csv").open(newline="") as src:
        joint=[int(row["uid"]) for row in csv.DictReader(src) if row["kind"]=="joint"]
    joint.sort(key=lambda i:order(key,i))
    feasible={uid for uid,*_ in edits["repair"]}.intersection(joint)
    require(len(feasible)==44 and len(joint)==191,"recipient counts")
    def subset(mode,ids):
        return [v for v in edits[mode] if v[0] in ids]
    doses={f"n{n}":subset("IR",set(joint[:n])) for n in COUNTS}
    return dict(base=[],**doses,all=edits["IR"],I64=subset("I",joint[:64]),
                R64=subset("R",joint[:64]),silent64=subset("sham",joint[:64]),
                correct44=subset("repair",feasible),raw44=subset("IR",feasible))


def others():
    with (HERE/"transport.csv").open(newline="") as f:
        return [x for x in csv.DictReader(f) if x["arm"]=="S2400" and int(x["seed"])!=s.SEED
                and int(x["prefix_either"] or 0)>0]


def prepare(archive,out):
    """Populate small lookup tables from the prior census. Needed only to rebuild these inputs."""
    out.mkdir()
    rows=[]
    for row in others():
        seed=int(row["seed"])
        if row["batch"]=="original":
            path=archive/f"origin_link/cohort/cases/{seed}_S2400/source.z"
            panel=archive/"opening/fresh/panel.csv"
        else:
            path=archive/f'origin_link/{dict(repeat="validation",forecast="forecast")[row["batch"]]}/snapshots/{seed}.source.z'
            panel=path.parents[1]/"panel.csv"
        with panel.open(newline="") as f:
            prefix=next(x["prefix"] for x in csv.DictReader(f) if int(x["seed"])==seed and
                        x["arm"]=="pool128" and x["duration"]=="2400")
        raw=zlib.decompress(path.read_bytes())
        require(sha256(raw).hexdigest()==row["frame"],"cross origin source")
        agents=s.a.census(raw,57600,512)
        hits=0
        for uid,(pair,h,age,hist) in sorted(agents.items()):
            units=s.a.unroll(s.expressed(pair),len(h),hist)
            require(tuple(x.actual for x in units)==h,"hidden")
            if len(h)<3 or not units[1].gain or not units[2].gain or units[2].oriented!=s.a.GAP:
                continue
            if units[1].oriented!=s.a.RISE:
                continue
            hits+=1
            for side,idx,x,y in s.difference(pair,s.encode(pair,"joint","IR")):
                group=1 if s.PHYSICAL[idx] in (("input",2),("edge",2,0)) else 2
                rows.append(dict(seed=seed,prefix=prefix,uid=uid,side=side,index=idx,old=x,new=y,group=group))
        require(hits==int(row["prefix_either"]),"recipient polarity")
    s.save(out/"other_edits.csv",rows)


def transport(seed):
    edits=defaultdict(list)
    prefixes=set()
    with (HERE/"data/other_edits.csv").open(newline="") as f:
        for x in csv.DictReader(f):
            if int(x["seed"])==seed:
                v=tuple(int(x[k]) for k in ("uid","side","index","old","new","group"))
                prefixes.add(x["prefix"])
                edits["IR"].append(v)
                edits["I" if v[-1]==1 else "R"].append(v)
    require(len(prefixes)==1,"missing background")
    return prefixes.pop(),edits


def launch(out,jobs,dose=True,exe=None):
    out.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        if not exe:
            exe=r.build.build(Path(work),source=HERE/"lineage.cpp",customize=r.source.customize)
        def one(case):
            if dose:
                seed=s.SEED
                digest,prefix=s.SOURCE,r.PREFIX
                changes={}
                cases=[]
                for key in FIELDS[case::jobs]:
                    for mode,edit in plan(key).items():
                        label=f"{key}_{mode}"
                        cases.append((key,label))
                        changes[label]=edit
            else:
                seed=int(case["seed"])
                digest=case["frame"]
                prefix,changes=transport(seed)
                cases=[(key,m) for key in (seed,*OTHER) for m in POLARITY]
            path=out/str(case if dose else seed)
            dev,w,t=r.execute(exe,path,seed,cases,changes,digest,prefix)
            if dose:
                for x in w+t:
                    x[1]=x[1].split("_",1)[1]
            print("done",path.name,flush=True)
            return dev,w,t
        batch=list(pool.map(one,range(jobs) if dose else others()))
    if dose:
        require(all(q[0]==batch[0][0] for q in batch),"prefix disagreement")
        dev=batch[0][0]
        w=[x for key in FIELDS for _,rs,_ in batch for x in rs if x[0]==key]
        t=[x for key in FIELDS for _,_,rs in batch for x in rs if int(x[0])==key]
    else:
        dev,w,t=([v for item in batch for v in item[k]] for k in range(3))
    r.save(out/"development.csv",follow.HEADER,dev)
    r.save(out/"windows.csv",["field","mode",*follow.HEADER],w)
    r.save(out/"traces.csv",r.CENSUS,t)


def verify(root,dose,save=False):
    dev=a.read(root/"development.csv",follow.HEADER)
    w=a.read(root/"windows.csv",["field","mode",*follow.HEADER])
    t=a.read(root/"traces.csv",r.CENSUS)
    if dose:
        require(dev==a.read(HERE/"data/development.csv",follow.HEADER),"rank7 changed")
    result=[]
    for i,rec in enumerate([{"seed":s.SEED}] if dose else others()):
        seed=int(rec["seed"])
        for key in FIELDS if dose else [seed,*OTHER]:
            edits=plan(key) if dose else transport(seed)[1]
            for label in DOSE if dose else POLARITY:
                j=len(result)
                x=a.summary(seed,dev[i*24:i*24+24],w[j*4:j*4+4],t[j*5:j*5+5],key,label)
                require(x["initial_sites"]==len(edits[label]) and
                        x["edited"]==len({v[0] for v in edits[label]}),"edit census")
                x["first_uid"]=edits["n1"][0][0] if dose and label=="n1" else ""
                result.append(x)
            if dose:
                base=j+1-len(DOSE)
                for u,v in zip(w[4*base:4*base+4],w[4*(j-2):4*(j-2)+4],strict=True):
                    require(all(b==c or name=="point_changes" for name,b,c in zip(follow.HEADER,u[2:],v[2:])),
                            "sham behavioral change")
    require(len(result)==(144 if dose else 80) and len(dev)==(24 if dose else 120)
            and len(w)==4*len(result) and len(t)==5*len(result),"coverage")
    if save:
        s.save(root/"episodes.csv",result)
    else:
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"episodes.csv"
            s.save(p,result)
            require(p.read_bytes()==(root/"episodes.csv").read_bytes(),"summary drift")
    for mode in DOSE if dose else POLARITY:
        rows=[x for x in result if x["mode"]==mode]
        print(mode,len(rows),sum(x["alive"]>0 for x in rows),sum(x["overlap"]>0 for x in rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",choices=["dose","other"])
    cli.add_argument("root",type=Path)
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--generate",action="store_true")
    args=cli.parse_args()
    if args.generate:
        launch(args.root,args.jobs,args.panel=="dose")
    verify(args.root,args.panel=="dose",args.generate)
