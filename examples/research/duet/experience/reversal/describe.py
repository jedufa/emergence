"""Descriptive tables. These add no hypothesis tests to the frozen family."""
import argparse
from pathlib import Path
from statistics import mean,median

if __package__:
    from .audit import PATHS,FORKS,load,write,preference
else:
    from audit import PATHS,FORKS,load,write,preference


def cohort(root):
    worlds={}
    for x in load(root/"windows.csv"):
        key=x["path"]
        record=worlds.setdefault(int(x["seed"]),{})
        j=(key,int(x["epoch"])) if x["mode"]=="live" else (key,x["climate"],x["mode"])
        record[j]={k:int(v) for k,v in x.items() if k not in ("path","mode","climate")}
    return worlds


def sustained(r,path,end,sign):
    return all(x["alive"] and x["matched"]>=100 and
               sign*(x["prefer"]-x["avoid"])*20>=x["matched"]
               for x in (r[path,end-1],r[path,end]))


def phase(path,data):
    last=[p[path,15] for p in data]
    tail=[[p[path,i] for i in (13,14,15)] for p in data]
    up=sum(sustained(p,path,15,1) for p in data)
    down=sum(sustained(p,path,15,-1) for p in data)
    def fraction(x,k):
        return x[k]/max(x["alive"],1)
    return dict(path=path,n=len(data),alive=sum(x["alive"]>0 for x in last),
                viable=sum(x["alive"]*x["breeders"]>0 for x in last),
                mean_alive=mean(x["alive"] for x in last),
                breeders=mean(x["breeders"] for x in last),
                matched=sum(sum(x["matched"] for x in r)>0 for r in tail),
                response=mean(float(preference(r)) for r in tail),
                positive=up,negative=down,other=len(data)-up-down,
                delta=mean(fraction(x,"difference") for x in last),
                motor_gain=mean(fraction(x,"positive") for x in last),
                motor_loss=mean(fraction(x,"negative") for x in last),
                motor=mean(fraction(x,"positive")-fraction(x,"negative") for x in last))


def crossing(paths,data):
    selected=list(data)
    for path in paths[:-1]:
        selected=[p for p in selected if sustained(p,path,15,1 if path[-1]=="A" else -1)]
    path=paths[-1]
    sign=1 if path[-1]=="A" else -1
    times=[next((1600*i for i in range(2,16) if sustained(p,path,i,sign)),None) for p in selected]
    observed=[x for x in times if x is not None]
    return dict(path=path,requires=" ".join(paths[:-1]),n=len(selected),reached=len(observed),
                censored=len(selected)-len(observed),
                median_reached=median(observed) if observed else "",
                end=sum(sustained(p,path,15,sign) for p in selected))


def transfer(path,c,mode,data):
    rows=[p[path,c,mode] for p in data]
    return dict(path=path,climate=c,mode=mode,n=len(data),
                available=sum(r["ticks"]>0 for r in rows),
                alive=sum(r["alive"]>0 for r in rows),
                population=mean(r["alive"] for r in rows),
                capacity=sum(r["alive"]==512 for r in rows),
                occupancy=mean(r["decisions"]/2400 for r in rows),
                births=mean(r["births"] for r in rows),
                deaths=mean(256*bool(r["ticks"])+r["births"]-r["alive"] for r in rows),
                breeders=mean(r["breeders"] for r in rows),
                spoiled_attempts=mean(r["risky"]/max(r["gathers"],1) for r in rows),
                net=mean(r["earned"]-r["lost"] for r in rows),
                per_decision=mean((r["earned"]-r["lost"])/max(r["decisions"],1) for r in rows),
                measured=sum(r["matched"]>0 for r in rows),
                response=mean(float(preference([r])) for r in rows) if mode=="intact" else "")


def matched_harvest(a,b,c,mode,data):
    def net(p,path):
        r=p[path,c,mode]
        return (r["earned"]-r["lost"])/max(r["decisions"],1)
    left,right=(a,b) if c=="A" else (b,a)
    change=[net(p,left)-net(p,right) for p in data]
    return dict(home=left,other=right,climate=c,mode=mode,n=len(change),
                difference=mean(change),wins=sum(x>0 for x in change),
                ties=change.count(0),losses=sum(x<0 for x in change))


def ancestry(path,records):
    r=[x for x in records if x["path"]==path]
    out=dict(path=path,n=len(r))
    for k in ("copies","prior_copies","represented","steps","edits","unchanged","p_to_n","n_to_p","p_n_p"):
        out[k]=sum(int(x[k]) for x in r)
        denom="prior_copies" if k=="represented" else "copies"
        if k not in ("copies","prior_copies"):
            out["mean_"+k]=mean(int(x[k])/max(int(x[denom]),1) for x in r)
    return out


def describe(root):
    data=list(cohort(root).values())
    write(root/"phases.csv",[phase(name,data) for name in PATHS])
    subsets=[(name,) for name in PATHS[2:]]+[("A","AB"),("AB","ABA"),("A","AB","ABA")]
    write(root/"crossings.csv",[crossing(paths,data) for paths in subsets])
    write(root/"transfers.csv",[transfer(path,c,mode,data) for path in FORKS for c in "AB"
                                for mode in ("intact","same")])
    write(root/"harvest.csv",[matched_harvest(a,b,c,m,data)
                              for a,b in (("AA","AB"),("ABA","ABB"))
                              for c in "AB" for m in ("intact","same")])
    history=load(root/"ancestry.csv")
    write(root/"transmission.csv",[ancestry(path,history) for path in FORKS])
    completed={x["seed"] for x in load(root/"origin.csv") if float(x["sequence"])>0}
    carriers=[x for x in history if x["path"]=="ABA" and int(x["p_n_p"])]
    print("Physical gain-loss-gain origins",len(carriers),
          "also completing live sequence",sum(x["seed"] in completed for x in carriers))
    rows=load(root/"windows.csv")
    print("Census rows",len(rows),"recorded actions",sum(int(x["checked"]) for x in rows))
    for k in ("matched","coded","inexact"):
        print(k,sum(int(x[k]) for x in rows))
    if (root/"calendar.csv").exists():
        calendar=load(root/"calendar.csv")
        for c in "AB":
            gg,gb,bg,bb=[sum(int(x[k]) for x in calendar if x["climate"]==c)
                         for k in ("gg","gb","bg","bb")]
            print(c,"P(bad | bad)",bb/(bb+bg),"P(bad | good)",gb/(gb+gg))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    describe(p.parse_args().root)
