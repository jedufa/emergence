"""Frozen origin-level contrasts and descriptive movement times."""
import sys
from pathlib import Path
from statistics import mean

if __package__:
    from . import study
    from ....delay.paired import summarize
else:
    import study
    sys.path.insert(1,str(Path(__file__).resolve().parents[3]/"delay"))
    from paired import summarize


def response(rows):
    return sum(x["prefer"]-x["avoid"] for x in rows)/max(1,sum(x["matched"] for x in rows))


def motor(x):
    return (x["positive"]-x["negative"])/max(1,x["alive"])


def final(panel,path):
    return panel[path,study.EPOCHS]


def sustained(panel,path,epoch):
    """Two complete, adjacent windows in the intended direction."""
    sign=1 if path[-1]=="A" else -1
    for i in (epoch-1,epoch):
        r=panel[path,i]
        if (not r["alive"] or r["matched"]<100 or
                20*sign*(r["prefer"]-r["avoid"])<r["matched"]):
            return False
    return True


def timing(panel,path):
    return next((i*study.WINDOW for i in range(2,study.EPOCHS+1) if sustained(panel,path,i)),"")


def polarity(panel,path):
    last=study.EPOCHS
    return dict(live=response([panel[path,j] for j in range(last-2,last+1)]),
                motor=motor(final(panel,path)),
                garden=mean(response([panel[path,c,"intact"]]) for c in "AB"))


def fitness(panel,a,b,mode):
    """The home advantage of late A and late B genomes in the same fresh host."""
    left=panel[a,"A",mode]["breeders"]-panel[b,"A",mode]["breeders"]
    right=panel[b,"B",mode]["breeders"]-panel[a,"B",mode]["breeders"]
    return left,right,(left+right)/2


def outcomes(panel):
    row={}
    for path in ("cutA","cutB"):
        r=final(panel,path)
        row[path+"_viable"]=int(r["alive"]>0 and r["breeders"]>0)-.5
    p={name:polarity(panel,name) for name in study.FORKS}
    for trait in ("live","motor","garden"):
        v={name:vals[trait] for name,vals in p.items()}
        row[trait+"_A"]=v["A"]
        row[trait+"_negative_AB"]=-v["AB"]
        row[trait+"_ABA"]=v["ABA"]
        row[trait+"_first_switch"]=v["AA"]-v["AB"]
        row[trait+"_second_switch"]=v["ABA"]-v["ABB"]
    row["sequence"]=int(all(sustained(panel,name,study.EPOCHS) for name in ("A","AB","ABA")))-.5
    for suffix,a,b in (("first","AA","AB"),("second","ABA","ABB")):
        x,y,z=fitness(panel,a,b,"intact")
        row["advantage_A_"+suffix]=x
        row["advantage_B_"+suffix]=y
        row["advantage_mean_"+suffix]=z
        row["advantage_extra_"+suffix]=z-fitness(panel,a,b,"same")[2]
        for name,c in ((a,"A"),(b,"B")):
            row["history_"+name]=(panel[name,c,"intact"]["breeders"]-
                                   panel[name,c,"same"]["breeders"])
    assert len(row)==30
    return row


def trajectories(data):
    for path in study.PATHS:
        for i in range(1,study.EPOCHS+1):
            values=[p[path,i] for p in data]
            yield dict(path=path,epoch=i,ticks=i*study.WINDOW,
                       survival=sum(x["alive"]>0 for x in values),
                       breeding=sum(x["breeders"]>0 for x in values),
                       population=mean(x["alive"] for x in values),
                       breeders=mean(x["breeders"] for x in values),
                       paired=sum(x["matched"]>0 for x in values),
                       response=mean(response([x]) for x in values),
                       motor=mean(motor(x) for x in values),
                       net=mean(x["earned"]-x["lost"] for x in values))


def export(root,data,pilot):
    rows=[dict(seed=study.keys(i,pilot)[0],**outcomes(p)) for i,p in enumerate(data)]
    study.write(root/"origin.csv",rows)
    study.write(root/"trajectories.csv",list(trajectories(data)))
    times=[]
    for i,p in enumerate(data):
        for path in study.FORKS:
            times.append(dict(seed=study.keys(i,pilot)[0],path=path,first=timing(p,path),
                              terminal=int(sustained(p,path,study.EPOCHS)),**polarity(p,path)))
    study.write(root/"timing.csv",times)
    if not pilot:
        values={k:[r[k] for r in rows] for k in rows[0] if k!="seed"}
        study.write(root/"effects.csv",summarize(values,seed=2015723,draws=20000))
