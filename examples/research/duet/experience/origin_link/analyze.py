"""Verify scheduled fields and compare the selected world's responses to link removal."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin_link import run, history
from examples.research.duet.experience.origin_link.trace import TRIPLES, SEED, require, write
from examples.research.duet.experience.opening import long_analysis


def treatments(field,chosen,triangle=False):
    i,j,k=chosen
    if triangle:
        return [("triangle",-1,-1),("direct",0,2)]
    out=[("intact",-1,-1),("cut",i,j),("cut",j,k)]
    out.extend((m,-1,-1) for m in ("pair","none","two","three"))
    if field==SEED:
        out.append(("sham",-1,-1))
        out.extend(("cut",x,y) for x,y in combinations(range(6),2) if (x,y) not in ((i,j),(j,k)))
    return out


def check_counts(summary,root):
    with (summary/"paths.csv").open(newline="") as src:
        data=list(csv.DictReader(src))
    require(len(data)==len(TRIPLES),"path count")
    chosen=min(TRIPLES,key=lambda e:(-int(data[TRIPLES.index(e)]["source"]),e))
    with (root/"counts.csv").open(newline="") as src:
        calc=list(csv.DictReader(src))
        require(calc==[{k:r[k] for k in ("i","j","k","source")} for r in data],
                "source path census")
    require(chosen==(0,1,2),"selected triple changed")
    return chosen


def read(path,chosen,original,triangle):
    ref=original[0][0]
    require((path/"prefix.sha256").read_text()==ref+"\n","source prefix")
    with (path/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==run.HEADER,"stress header")
        require([next(reader,None) for _ in range(24)]==
                [[str(SEED),"source","-1","-1","0","0",*r[1:]] for r in original[:24]],
                "mild history mismatch")
        inventory={}
        for field in run.FIELDS:
            for m,u,v in treatments(field,chosen,triangle):
                block=[next(reader,[]) for _ in range(4)]
                require(all(len(r)==len(run.HEADER) and r[:4]==[str(field),m,str(u),str(v)] and
                            r[4:6]==block[0][4:6] for r in block),"changed branch")
                affected,removed=map(int,block[0][4:6])
                require(0<=affected<=512 and affected<=removed<=15*affected and
                        (m not in ("intact","sham","two","three") or not affected) and
                        (m not in ("cut","direct") or removed==affected),"altered connections")
                if m in ("pair","none","cut","triangle","direct"):
                    token=(m,u,v)
                    require(inventory.setdefault(token,(affected,removed))==(affected,removed),
                            "different initial connections")
                branch=[[ref,*r[6:]] for r in block]
                short=m in ("two","three")
                phase="short" if short else "hard"
                if not short:
                    tab=long_analysis.validate(SEED,"S2400",original[:24]+branch,solo=True)
                else:
                    # A copy with limited history suppresses decision probes.
                    class Spec:
                        SOLO=[("source",i) for i in range(1,25)]+[("short",i) for i in range(1,5)]
                        config=staticmethod(run.follow.config)
                        HEADER=run.follow.HEADER
                    tab=long_analysis.validate(SEED,"S2400",original[:24]+branch,solo=True,study=Spec)
                if field==SEED and m in ("intact","sham"):
                    require(original[24:]==branch,"intact challenge altered")
                data=[tab[phase,i] for i in range(1,5)]
                last=data[-1]
                def total(k):
                    return sum(v[k] for v in data)
                if m=="none":
                    require(not total("links") and not total("deep"),"residual edge")
                if m=="pair":
                    require(total("links")<=2*total("active"),"extra connection")
                if m=="triangle":
                    require(total("links")<=3*total("active"),"extra connection")
                name=m+str(u)+str(v) if m=="cut" else m
                yield dict(field=field,intervention=name,affected=affected,removed=removed,
                           alive=int(last["active"]>0),end=last["active"],ticks=total("ticks"),
                           extinction=None if last["active"] else 57600+total("ticks"),
                           births=total("births"),decisions=total("decisions"),
                           last_deep=last["deep"],payments=total("paid"),
                           net=total("earned")-total("lost"),changed_scores=total("altered")),branch
        require(next(reader,None) is None,"trailing field observations")


def contrasts(rows):
    for name in ("cut01","cut12","pair","none","two","three","triangle","direct"):
        pairs=[(rows[f,"intact"],rows[f,name]) for f in run.FIELDS[1:]]
        yield dict(mode=name,fields=len(pairs),intact=sum(a["alive"] for a,b in pairs),
                   changed=sum(b["alive"] for a,b in pairs),
                   only_intact=sum(a["alive"]>b["alive"] for a,b in pairs),
                   only_changed=sum(a["alive"]<b["alive"] for a,b in pairs),
                   both=sum(a["alive"] and b["alive"] for a,b in pairs),
                   neither=sum(not a["alive"] and not b["alive"] for a,b in pairs),
                   median_ticks=median(b["ticks"] for a,b in pairs),median_end=median(b["end"] for a,b in pairs))


def analyze(root,shared,out):
    rows={}
    base=history.original(shared)
    raw={}
    for folder in ("stress","triangle"):
        triple=check_counts(root/"res",root/folder)
        for row,branch in read(root/folder,triple,base,folder=="triangle"):
            key=(row["field"],row["intervention"])
            require(key not in rows,"duplicate field and treatment")
            rows[key],raw[key]=row,branch
    require(raw[SEED,"cut02"]==raw[SEED,"direct"],"independent direct link ablation")
    require(rows[SEED,"cut02"]["affected"]==rows[SEED,"direct"]["affected"],"direct link count")
    joint=[]
    for f in run.FIELDS:
        live={m:r["alive"] for (field,m),r in rows.items() if f==field}
        necessary=live["intact"] and not (live["cut01"] or live["cut12"])
        joint.append(dict(field=f,original=int(f==SEED),necessary=int(necessary),
                          pair_enough=int(necessary and live["pair"]),
                          three_edges=int(necessary and not live["direct"]),
                          triangle_survives=live["triangle"],**{k:v for k,v in live.items()
                          if k in ("intact","cut01","cut12","pair","none","two","three","direct")}))
    out.mkdir(parents=True)
    write(out/"futures.csv",rows.values())
    write(out/"fields.csv",joint)
    write(out/"discordance.csv",contrasts(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("shared",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    analyze(args.root,args.shared,args.out)
