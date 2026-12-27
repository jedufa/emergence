"""Audit matched restoration experiments and reconstruct filters in every saved frame."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import sys
import argparse
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import analyze as a,run as r,screen as s,exception as e
from examples.research.duet.experience.opening import follow
from examples.research.duet.experience.upkeep.analyze import validate
from examples.research.duet.experience.origin_link.trace import require

VARIANTS=("marks","parallel","remove_votes","put_votes_back")
HEAD=["field","next","kind","frozen"]
LOCI=[s.INDEX[k] for k in [("input",2),("edge",2,0),*(("motor",1,j) for j in range(7))]]
VOTES={s.INDEX["motor",1,k] for k in (0,5)}


def frame(path,alive,tick):
    raw=path.read_bytes()
    agents=s.a.census(raw,tick,alive)
    count=Counter()
    for pair,h,age,hist in agents.values():
        u=s.a.unroll(s.expressed(pair),len(h),hist)
        require(tuple(v.actual for v in u)==h,"hidden mismatch")
        pats={v.oriented for v in u if v.gain}
        rise=s.a.RISE in pats
        gap=s.a.GAP in pats
        count.update(older=s.a.OLDER in pats,curve=s.a.CURVE in pats,gap=gap,rise=rise,
                     fall=s.a.reverse(s.a.RISE) in pats,gap_rise=gap and rise)
    return dict(name=path.name,tick=tick,live=alive,**{k:count[k] for k in
                ("older","curve","gap","rise","fall","gap_rise")},sha256=sha256(raw).hexdigest()),agents


def contrast(key,states):
    n=Counter()
    require(all(set(x)==set(states[0]) for x in states),"changed people")
    for uid in states[0]:
        agents=[x[uid] for x in states]
        require(all(a[2:]==agents[0][2:] for a in agents),"changed readings")
        altered=set()
        for side in [0,1]:
            strands=[v[0][side][1] for v in agents]
            for k,(m,p,u,v) in enumerate(zip(*strands,strict=True)):
                require((u,v)==((p,m) if k in VOTES else (m,p)),"not reciprocal")
                if m!=p:
                    require(k in LOCI,"non-target change")
                    altered.add(k)
                    n[k]+=1
        n["agents"]+=bool(altered)
        n["vote_agents"]+=bool(altered&VOTES)
    return dict(field=key,live=len(states[0]),agents=n["agents"],vote_agents=n["vote_agents"],
                **{f"site{k}":n[k] for k in LOCI})


def blocks(key,shadow):
    if shadow:
        for i,name in enumerate(VARIANTS):
            for field in [key]+(e.NEW if key==e.SELECT else []):
                for f in (0,1):
                    yield field,name,f,f"{field}.{i}.{f}"
    else:
        for field,m in e.futures(key):
            yield field,"third" if m&1 else "marks",int(m>=2),f"{field}.{m}"


def recover(root,out,shadow=False,prior=None):
    out.mkdir()
    with (HERE/"data/windows.csv").open(newline="") as src:
        old={(int(v["field"]),int(v["part"])):[v[k] for k in follow.HEADER]
             for v in csv.DictReader(src) if v["mode"]=="undoIR"}
    dev=a.read(HERE/"data/development.csv",follow.HEADER)
    records,frames,comparisons=[],[],[]
    if shadow:
        reference=a.read(prior/"windows.csv",HEAD+follow.HEADER)
        prev={v["name"]:v["sha256"] for v in csv.DictReader((prior/"frames.csv").open())}
    folders=sorted((d for d in root.iterdir() if d.name.isnumeric()),key=lambda d:int(d.name))
    for ix,d in enumerate(folders):
        require(sha256((d/"source").read_bytes()).hexdigest()==s.SOURCE and
                sha256((d/"prefix").read_bytes()).hexdigest()==r.PREFIX,"history identity")
        w=iter(csv.reader((d/"windows").read_text().splitlines()))
        log=iter(csv.reader((d/"log").read_text().splitlines()))
        require([[r.PREFIX,*next(w)] for j in range(24)]==dev,"development")
        for key in r.FIELDS[ix::len(folders)]:
            first=[r.PREFIX,*next(w)]
            require(first==old[key,1],"diverged before restoration")
            meta=next(log)
            live=int(first[follow.HEADER.index("active")])
            require(meta[:4]==[str(key),"clean","1",str(live)] and int(meta[4])==0 and
                    int(meta[12])==int(first[follow.HEADER.index("births")]),"restored ledger")
            before,people=frame(d/f"{key}.before",live,61200)
            frames.append(before)
            states=[]
            for suffix in (["v0","v1","v2","v3"] if shadow else ["after"]):
                snap,agents=frame(d/f"{key}.{suffix}",live,61200)
                frames.append(snap)
                states.append(agents)
                require(people.keys()==agents.keys() and all(people[u][2:]==agents[u][2:] for u in people),
                        "changed identities or inputs")
            if shadow:
                require(before["sha256"]==prev[before["name"]] and
                        frames[-4]["sha256"]==prev[f"{key}.after"],"changed restoration")
                comparisons.append(contrast(key,states))
            for field,mode,frozen,label in blocks(key,shadow):
                for part in (2,3,4):
                    row=[r.PREFIX,*next(w)]
                    check=next(log)
                    obs=dict(zip(follow.HEADER,row,strict=True))
                    require(check[:4]==[str(key),label,str(part),obs["active"]] and
                            check[12]==obs["births"] and not any(map(int,check[4:7]+check[11:12]+check[13:])),
                            "unmarked births")
                    if mode=="marks" and not frozen and field==key:
                        require(row==old[key,part],"baseline trajectory")
                    rec=[str(key),str(field),mode,str(frozen),*row]
                    records.append(rec)
                    if not shadow:
                        snap,_=frame(d/f"{key}.{label}.{part}",int(obs["active"]),int(obs["start"])+int(obs["ticks"]))
                        frames.append(snap)
        require(next(w,None) is None and next(log,None) is None,"trailing observation")
    records.sort(key=lambda x:(int(x[0]),int(x[1]),x[2],int(x[3]),int(x[4+follow.HEADER.index("part")])))
    if shadow:
        require([v for v in records if v[2]=="marks"]==[v for v in reference if v[2]=="marks"],
                "restored control changed")
        s.save(out/"residual.csv",sorted(comparisons,key=lambda x:x["field"]))
    r.save(out/"windows.csv",HEAD+follow.HEADER,records)
    s.save(out/"frames.csv",sorted(frames,key=lambda x:x["name"]))
    verify(out,shadow,True)


def verify(out,shadow,save=False):
    dev=a.read(HERE/"data/development.csv",follow.HEADER)
    with (HERE/"data/windows.csv").open(newline="") as src:
        old={(int(v["field"]),int(v["part"])):[v[k] for k in follow.HEADER]
             for v in csv.DictReader(src) if v["mode"]=="undoIR"}
    with (out/"frames.csv").open(newline="") as src:
        frames={v["name"]:v for v in csv.DictReader(src)}
    require(len(frames)==(45 if shadow else 243),"frame coverage")
    w=a.read(out/"windows.csv",HEAD+follow.HEADER)
    require(len(w)==(504 if shadow else 225),"coverage")
    rows=[]
    for key in r.FIELDS:
        for field,mode,frozen,label in blocks(key,shadow):
            match=[str(key),str(field),mode,str(frozen)]
            chunk=[rec[4:] for rec in w if rec[:4]==match]
            phase="third" if mode=="third" else "hard"
            spec=follow.SOLO[:24]+[(phase,i) for i in (1,2,3,4)]
            # The first window was untreated. The upstream validator assumes
            # one phase throughout, so validate the prefix separately, then
            # use the factual ending as parent of a three-part new phase.
            if phase=="third":
                spec=follow.SOLO[:25]+[("third",i) for i in (1,2,3)]
                chunk=[v.copy() for v in chunk]
                for i,v in enumerate(chunk,1):
                    require(v[follow.HEADER.index("part")]==str(i+1),"unexpected part")
                    v[follow.HEADER.index("part")]=str(i)
            require(len(chunk)==3 and all(rec[0]==r.PREFIX for rec in chunk),"missing or wrong history")
            table=validate(s.SEED,"pool128",[v[-len(r.build.a.HEADER):] for v in dev+[old[key,1]]+chunk],
                           spec=spec,parents={"third":("hard",1)})
            xs=[table[phase,i] for i in ((1,2,3) if phase=="third" else (2,3,4))]
            if frozen:
                require(not any(x[k] for x in xs for k in
                    ("point_changes","additions","deletions","up_attempts","down_attempts")),"mutation leak")
            if field==key and not frozen and mode=="marks":
                require(chunk==[old[key,i] for i in (2,3,4)],"baseline drift")
            last=xs[-1]
            summary=dict(field=key,next=field,kind=mode,frozen=frozen,
                         start=table["hard",1]["active"],end=last["active"],
                         final_tick=last["start"]+last["ticks"])
            for k in ("births","decisions","altered","point_changes"):
                summary[k]=sum(x[k] for x in xs)
            if not shadow:
                frame=frames[f"{key}.{label}.4"]
                require(int(frame["live"])==last["active"] and int(frame["tick"])==summary["final_tick"],
                        "state disagreement")
                summary.update({k:frame[k] for k in ("older","curve","gap","rise","fall","gap_rise")})
            rows.append(summary)
    if save:
        s.save(out/"episodes.csv",rows)
    else:
        with tempfile.TemporaryDirectory() as work:
            fresh=Path(work)/"episodes.csv"
            s.save(fresh,rows)
            require(fresh.read_bytes()==(out/"episodes.csv").read_bytes(),"summary drift")
    for group in [False,True]:
        print("new" if group else "same",Counter((v["kind"],v["frozen"]) for v in rows
                                                 if v["end"] and (v["field"]!=v["next"])==group))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--shadow",action="store_true")
    cli.add_argument("--prior",type=Path,default=HERE/"exception")
    args=cli.parse_args()
    if args.raw:
        recover(args.raw,args.out,args.shadow,args.prior)
    else:
        verify(args.out,args.shadow)
