"""Cross-check the archived panel without using study.py or its scoring functions."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

import numpy as np

if __package__:
    from . import build
else:
    import build

PATHS=("cutA","cutB","B","A","AA","AB","ABB","ABA")
FORKS=PATHS[3:]


def keys(i,pilot):
    return (1050000013+2111*i,1060000019+2179*i) if pilot else (2010000019+2111*i,2020000023+2179*i)


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def sign(x):
    return int(x>0)-int(x<0)


def direction(a,b):
    """Evaluate the diploid circuit with raw 31→32 and 33→32 traces."""
    if len(a)!=22 or len(b)!=22 or set(a+b)-set("0123456"):
        raise ValueError("invalid physical data")
    g=[int(x)+int(y)-6 for x,y in zip(a,b)]
    outputs=[]
    for previous in (31,33):
        h=[0,0]
        for x in (previous,32):
            h=[x*sign(g[i])+sum(h[j]*sign(g[4+i*2+j]) for j in (0,1)
                                if g[i+2]>g[j+2]) for i in (0,1)]
        outputs.append(list(map(sign,h)))
    u,d=outputs
    delta=sum((u[i]-d[i])*(g[18+i]-g[8+i]) for i in (0,1))
    return int(u!=d),sign(delta)


def chromosome_records(rows,path,previous,endpoint):
    bank={}
    steps=edits=same=0
    represented=set()
    counts=dict(diff=0,pos=0,neg=0,p_to_n=0,n_to_p=0,p_n_p=0)
    for r in rows:
        uid=int(r["id"])
        if r["path"]!=path or uid in bank:
            raise ValueError("bad census identity")
        a,b=r["copy0"],r["copy1"]
        diff,sgn=direction(a,b)
        counts["diff"]+=diff
        counts["pos"]+=sgn==1
        counts["neg"]+=sgn==-1
        for k in ("0","1"):
            tag=int(r["prior"+k]),int(r["side"+k])
            if tag[0] not in previous or tag[1] not in (0,1):
                raise ValueError("unknown inherited strand")
            # A marker names the particular homolog, not just its carrier.
            ancestor,history=previous[tag[0]][tag[1]]
            represented.add(tag)
            copy=r["copy"+k]
            n,m=int(r["steps"+k]),int(r["edits"+k])
            distances=[abs(int(x)-int(y)) for x,y in zip(ancestor,copy)]
            if (max(distances)>n or m<sum(distances) or m>22*n or (m-sum(distances))%2 or
                    (not n and tag!=(uid,int(k)))):
                raise ValueError("strand history contradicts the recorded alleles")
            steps+=n
            edits+=m
            same+=m==0
            chain=history+(sgn,)
            counts["p_to_n"]+=chain[-2:]==(1,-1)
            counts["n_to_p"]+=chain[-2:]==(-1,1)
            counts["p_n_p"]+=chain[-3:]==(1,-1,1)
            bank.setdefault(uid,[]).append((copy,chain))
    if (len(bank),counts["diff"],counts["pos"],counts["neg"])!=tuple(
            endpoint[k] for k in ("alive","difference","positive","negative")):
        raise ValueError("independent motor census mismatch")
    stats=dict(path=path,individuals=len(bank),prior_copies=2*len(previous),copies=2*len(bank),
               represented=len(represented),steps=steps,edits=edits,unchanged=same,**counts)
    return bank,stats


def read_block(root,index,seed,host,w,c):
    data={}
    strands={name:[] for name in FORKS}
    with (root/f"{index:03}.csv").open() as f:
        for record in csv.reader(f):
            if record[0] not in ("W","C") or record[1]!=str(seed):
                raise ValueError("wrong origin or record")
            row=next(w if record[0]=="W" else c,None)
            if row is None or list(row.values())!=record[1:]:
                raise ValueError("combined tables differ from raw rows")
            if record[0]=="C":
                strands[row["path"]].append(row)
                continue
            if int(row["host"])!=host:
                raise ValueError("wrong recipient")
            path=row["path"]
            key=(path,int(row["epoch"])) if row["mode"]=="live" else (path,row["climate"],row["mode"])
            if key in data or (len(key)==2 and row["climate"]!=path[-1]):
                raise ValueError("duplicated or mislabelled branch")
            x={k:int(v) for k,v in row.items() if k not in ("mode","path","climate")}
            if (x["first"]!=x["breeders"] or x["matched"]!=sum(x[k] for k in ("prefer","avoid","stable","absent"))
                    or (path.startswith("cut") and (x["prefer"] or x["avoid"]))):
                raise ValueError("inconsistent action or breeder records")
            data[key]=x
    schedule={(p,i) for p in PATHS for i in range(1,16)}
    schedule|={(p,climate,kind) for p in FORKS for climate in "AB" for kind in ("intact","same")}
    if set(data)!=schedule:
        raise ValueError("missing branches")
    banks={"":dict.fromkeys(range(1,257),[("3"*22,())]*2)}
    histories=[]
    for path in FORKS:
        banks[path],stats=chromosome_records(strands[path],path,banks[path[:-1]],data[path,15])
        histories.append(dict(seed=seed,**stats))
    return data,histories


def preference(rows):
    counts=np.array([[r[k] for k in ("prefer","avoid","stable","absent")] for r in rows]).sum(axis=0)
    return (counts[0]-counts[1])/max(1,int(counts.sum()))


def measures(data):
    result=[]
    passed=True
    v={}
    for path in ("cutA","cutB"):
        r=data[path,15]
        result.append(float(min(r["alive"],r["breeders"])>0)-.5)
    for path in FORKS:
        live=[data[path,i] for i in (13,14,15)]
        r=live[-1]
        v[path]=np.array([preference(live),(r["positive"]-r["negative"])/max(r["alive"],1),
                          np.mean([preference([data[path,c,"intact"]]) for c in "AB"])])
        if path in ("A","AB","ABA"):
            for z in live[1:]:
                d=preference([z])*(-1 if path=="AB" else 1)
                passed=passed and z["alive"]>0 and z["matched"]>=100 and d>=.05
    result.extend(np.stack([v["A"],-v["AB"],v["ABA"],v["AA"]-v["AB"],v["ABA"]-v["ABB"]],axis=1).ravel())
    result.append(float(passed)-.5)
    for pair in (("AA","AB"),("ABA","ABB")):
        x=np.array([[[data[p,c,m]["breeders"] for c in "AB"] for p in pair] for m in ("intact","same")])
        delta=np.diagonal(x,axis1=1,axis2=2)-np.diagonal(x[:,::-1,:],axis1=1,axis2=2)
        advantage=delta.mean(axis=1)
        result.extend([*delta[0],advantage[0],advantage[0]-advantage[1],x[0,0,0]-x[1,0,0],x[0,1,1]-x[1,1,1]])
    return result


def compare(data,root,pilot):
    recorded=load(root/"origin.csv")
    v=np.array([measures(p) for p in data])
    if len(recorded)!=len(data) or v.shape!=(len(data),30):
        raise ValueError("incomplete effect vectors")
    for i,r in enumerate(recorded):
        if int(r["seed"])!=keys(i,pilot)[0]:
            raise ValueError("incorrect effect order")
        np.testing.assert_allclose(v[i],list(map(float,list(r.values())[1:])),rtol=0,atol=1e-12)
    if pilot:
        return
    effects=load(root/"effects.csv")
    if len(effects)!=30 or [e["name"] for e in effects]!=list(recorded[0])[1:]:
        raise ValueError("wrong family")
    n=len(data)
    index=np.random.default_rng(2015723).integers(n,size=(20000,n))
    weights=np.array([np.bincount(r,minlength=n) for r in index])
    tails=np.quantile(weights@v/n,[.025,.975,1/1200,1199/1200],axis=0)
    for j,e in enumerate(effects):
        empirical=[int(e[k]) for k in ("wins","ties","losses")]
        if empirical!=[int(np.sum(np.sign(v[:,j])==s)) for s in (1,0,-1)] or int(e["n"])!=n:
            raise ValueError("wrong win counts")
        np.testing.assert_allclose([v[:,j].mean(),*tails[:,j]],
            [float(e[k]) for k in ("mean","lower95","upper95","lower_family","upper_family")],rtol=0,atol=1e-9)


def calendar(root,pilot):
    text="".join("%d %d\n"%keys(i,pilot) for i in range(4 if pilot else 80))
    with tempfile.TemporaryDirectory(dir=root.resolve()) as tmp:
        exe=build.build(Path(tmp),"calendar.cpp")
        raw=subprocess.check_output([exe],input=text,text=True)
    (root/"calendar.csv").write_text(raw)


def audit(root,pilot):
    n=4 if pilot else 80
    histories=[]
    data=[]
    with (root/"windows.csv").open() as wf,(root/"chromosomes.csv").open() as cf:
        w,c=csv.DictReader(wf),csv.DictReader(cf)
        for i in range(n):
            values,h=read_block(root,i,*keys(i,pilot),w,c)
            histories.extend(h)
            data.append(values)
        if next(w,None) or next(c,None):
            raise ValueError("unexpected combined records")
    compare(data,root,pilot)
    write(root/"ancestry.csv",histories)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--calendar",action="store_true")
    args=p.parse_args()
    cases=audit(args.root,args.pilot)
    if args.calendar:
        calendar(args.root,args.pilot)
    print(f"Verified {len(cases)} paired origins, 30 effects and each inherited strand")
