"""Verify balanced intervention doses, previous controls and the ten planned contrasts."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import re
import sys
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.natural_ties.matched import run
from examples.research.duet.experience.natural_ties import verify as parent

require=run.base.require
render=parent.f.render
DATA=HERE/"data"
CALIBRATION={0:"control",5:"C_tie",6:"C_unequal"}
COMMON="active power deep ticks decisions births paid checked_copies gathers good bad earned lost".split()
METHODS=("count","type")


def schedule():
    for seed,fields in run.assign().items():
        if seed in parent.CONTROL:
            for arm in CALIBRATION:
                yield seed,parent.f.ROSTER[seed][1],arm
        for key in fields:
            for arm in range(5):
                yield seed,key,arm


def read(folder):
    digest=sha256(zlib.decompress((folder/"prefix.z").read_bytes())).hexdigest()
    n=len(run.base.EXTRA)
    with (folder/"windows").open(newline="") as src:
        it=csv.reader(src)
        history=[]
        for _ in range(28):
            r=next(it)
            history.append(dict(zip(run.base.HEADER,[*r[:n],digest,*r[n:]],strict=True)))
        windows=[]
        types=[]
        for kind,*values in it:
            require(kind in ("window","type"),"unknown row")
            window=kind=="window"
            labels=run.WINDOW if window else run.TYPES
            (windows if window else types).append(dict(zip(labels,map(int,values),strict=True)))
    # The paired driver emits both arms at each 3,600-step boundary.
    # Group by continuation before checking its four consecutive windows.
    # All calibration fields precede all fresh fields by construction.
    def key(r):
        return tuple(r[k] for k in run.LABEL)
    return history,sorted(windows,key=key),sorted(types,key=key)


def import_raw(raw):
    windows=[]
    types=[]
    states={}
    previous=iter(run.base.read(parent.f.DATA/"windows.csv"))
    prior=parent.f.references()
    require({p.name for p in raw.iterdir()}==set(map(str,run.assign())),"incomplete run")
    for seed in run.assign():
        folder=raw/str(seed)
        history,blocks,transitions=read(folder)
        parent.f.original(seed,history,prior,folder)
        require(history==[next(previous) for _ in range(28)],"different historical windows")
        next(previous)
        strands={x for pair,*_ in parent.trace.snapshot(parent.f.frame(folder,"entry")).values() for x in pair}
        births,mutations=(sum(int(r[k]) for r in history) for k in ("births","native_mutations"))
        labels=["source","entry"]
        for i in range(0,len(blocks),4):
            chunk=blocks[i:i+4]
            v=chunk[-1]
            digest=""
            if v["active"]:
                label=f'{v["field"]}.{v["arm"]}'
                labels.append(label)
                buf=parent.f.frame(folder,label)
                parent.check_frame(seed,buf,dict(**v,start=82800),strands,
                                   births+sum(r["births"] for r in chunk),mutations)
                digest=sha256(buf).hexdigest()
            states[seed,v["field"],v["arm"]]=digest
        parent.receipts(folder,labels)
        windows.extend(blocks)
        types.extend(transitions)
    return windows,types,states


def compact(data):
    def numbers(name,header):
        records=[]
        for path in sorted(data.glob(name+"_*.csv")):
            with path.open(newline="") as f:
                rows=csv.reader(f)
                require(next(rows)==header,"invalid header")
                records.extend(dict(zip(header,map(int,r),strict=True)) for r in rows)
        return records
    states={(int(r["seed"]),int(r["field"]),int(r["arm"])):r["sha256"]
            for r in run.base.read(data/"episodes.csv")}
    return numbers("windows",run.WINDOW),numbers("transitions",run.TYPES),states


def prior_calibration():
    checks={}
    states={}
    for path in sorted(parent.DATA.glob("windows_*.csv")):
        for r in run.base.read(path):
            seed=int(r["seed"])
            if seed in parent.CONTROL and int(r["field"])==parent.f.ROSTER[seed][1]:
                key=(seed,run.base.MODES[int(r["mode"])],int(r["part"])-4)
                checks[key]={k:int(r[k]) for k in COMMON}
    for r in run.base.read(parent.DATA/"episodes.csv"):
        seed=int(r["seed"])
        if seed in parent.CONTROL and int(r["field"])==parent.f.ROSTER[seed][1]:
            states[seed,r["branch"]]=r["sha256"]
    return checks,states


def validate_effect(v):
    require(all(v[k]>=0 for k in run.EFFECT if k not in ("original","revised")),"negative counts")
    require(v["original"]-v["revised"]==v["regret"]-v["credit"],"counterfactual arithmetic")
    require(v["gains"]+v["losses"]<=v["applied"]<=v["candidates"] and
            v["gains"]<=v["credit"] and v["losses"]<=v["regret"] and
            v["good_site"]+v["bad_site"]<=v["applied"] and
            v["good_site"]<=v["positive"]<=7*v["good_site"] and
            v["bad_site"]<=v["negative"]<=7*v["bad_site"],"invalid exposure")
    if not v["applied"]:
        require(not any(v[k] for k in run.EFFECT),"effect without application")


def validate_window(v,by_type,previous):
    validate_effect(v)
    n=v["ticks"]
    require(0<=n<=3600 and bool(n)==bool(previous) and (not v["active"] or n==3600) and
            0<=v["deep"]<=v["active"]<=min(previous+v["births"],512) and
            v["deep"]*3<=v["power"]<=v["active"]*6 and
            n<=v["decisions"]<=512*n and 0<=2*v["births"]==v["checked_copies"]<=v["decisions"] and
            0<=v["paid"]<=v["decisions"] and
            0<=v["good"]+v["bad"]<=v["gathers"]<=v["decisions"] and
            0<=v["good"]<=v["earned"]<=7*v["good"] and 0<=v["bad"]<=v["lost"]<=7*v["bad"],
            "life-cycle audit")
    require(0<=v["applied_ticks"]<=n and v["applied_ticks"]<=v["applied"]<=512*v["applied_ticks"] and
            0<=v["common"]<=v["paired_ticks"]<=n and
            0<=v["candidates"]<=v["eligible"]<=v["decisions"],"matching opportunities")
    if v["arm"]==0 or v["arm"] in (5,6):
        require(not v["paired_ticks"] and v["applied"]==v["candidates"] and
                (v["arm"] or not v["eligible"]),"uncoupled arm")
    require(all(v[k]==sum(r[k] for r in by_type.values()) for k in ("candidates",*run.EFFECT)),
            "transition totals")


def check_pair(left,right,typed):
    a,x=left
    b,y=right
    require(a["applied"]==b["applied"] and a["paired_ticks"]==b["paired_ticks"]==min(a["ticks"],b["ticks"])
            and a["applied_ticks"]==b["applied_ticks"]<=a["common"]==b["common"],"dose mismatch")
    if typed:
        def moves(table):
            return {k:v["applied"] for k,v in table.items() if v["applied"]}
        require(moves(x)==moves(y),"transition direction mismatch")
    else:
        require(a["applied_ticks"]==a["common"],"missed available match")


def validate(windows,types,states):
    calibration,digests=prior_calibration()
    known={int(v["seed"]):int(v["active"]) for v in run.base.read(parent.f.DATA/"windows.csv")
           if v["phase"]=="hard" and v["part"]=="4"}
    groups=defaultdict(dict)
    for r in types:
        key=tuple(r[k] for k in run.LABEL)
        op=r["real"],r["other"]
        require(op not in groups[key] and min(op)>=0 and max(op)<7 and
                op[0]!=op[1] and r["candidates"]>0,"invalid transition row")
        validate_effect(r)
        if op[0] in (0,5):
            expect=r["positive"]-r["negative"]-r["applied"] if op[0]==5 else 0
            require(r["original"]==expect,"original harvest")
        if op[1] in (0,5):
            expect=r["positive"]-r["negative"]-r["applied"] if op[1]==5 else 0
            require(r["revised"]==expect,"revised harvest")
        groups[key][op]=r
    registered=list(schedule())
    require(len(windows)==4*len(registered) and set(registered)==set(states),"window count")
    pairs={}
    episodes=[]
    it=iter(windows)
    for seed,key,arm in registered:
        previous=known[seed]
        technical=key==parent.f.ROSTER[seed][1]
        chunk=[]
        for part in range(1,5):
            r=next(it)
            identity=(seed,key,arm,part)
            require(tuple(r[k] for k in run.LABEL)==identity,"incorrect window")
            transitions=groups.pop(identity,{})
            validate_window(r,transitions,previous)
            if technical:
                require({k:r[k] for k in COMMON}==calibration[seed,CALIBRATION[arm],part],
                        "single-step counts differ from earlier runner")
            if arm in (1,3):
                pairs[part]=r,transitions
            if arm in (2,4):
                check_pair(pairs.pop(part),(r,transitions),arm==4)
            chunk.append(r)
            previous=r["active"]
        digest=states[seed,key,arm]
        require(re.fullmatch("[a-f0-9]{64}",digest) if previous else not digest,"terminal digest")
        if technical:
            require(digest==digests[seed,CALIBRATION[arm]],"technical calibration state")
        record={k:sum(r[k] for r in chunk) for k in run.WINDOW[7:]}
        episodes.append(dict(seed=seed,field=key,arm=arm,branch=run.ARMS[arm],technical=int(technical),
                             live=previous,population_after_3600=chunk[0]["active"],**record,
                             direct_loss=record["original"]-record["revised"],sha256=digest))
    require(not pairs and not groups,"unassigned observations")
    return episodes


def sign(values):
    w=sum(v>0 for v in values)
    l=sum(v<0 for v in values)
    n=w+l
    p=Fraction(sum(comb(n,k) for k in range(n+1) if abs(n-2*k)>=abs(w-l)),2**n)
    ref=parent.exact(values)
    require((w,l,float(p))==(ref["wins"],ref["losses"],ref["p"]),"sign test disagreement")
    return dict(wins=w,losses=l,ties=len(values)-n,sum_difference=sum(values),
                p=p,adjusted=min(1,10*p),passed=int(w>l and 10*p<Fraction(1,20)))


def combine(group):
    totals={k:sum(r[k] for r in group) for k in ["live","ticks","decisions","births","paid","eligible",
            "candidates","paired_ticks","common","applied_ticks",*run.EFFECT,"direct_loss"]}
    n=totals["applied"]
    return dict(survived=sum(r["live"]>0 for r in group),**totals,
                loss_per_change=Fraction(totals["direct_loss"],n) if n else None)


def summarize(episodes):
    base=[r for r in episodes if not r["technical"]]
    require(len(base)==285,"fresh branches")
    origins=[]
    for seed in run.assign():
        for arm in run.ARMS[:5]:
            group=[r for r in base if r["seed"]==seed and r["branch"]==arm]
            require(len(group)==3,"three fields")
            origins.append(dict(seed=seed,branch=arm,**combine(group)))
    summary=[dict(branch=arm,**combine([r for r in base if r["branch"]==arm])) for arm in run.ARMS[:5]]
    tests=[]
    by_key={(r["seed"],r["branch"]):r for r in origins}
    for method in METHODS:
        a,b=method+"_tie",method+"_unequal"
        tests_for_pair=[(first,a,key) for key in ("decisions","survived") for first in ("control",b)]
        for first,second,endpoint in [*tests_for_pair,(a,b,"direct_loss")]:
            delta=[by_key[s,first][endpoint]-by_key[s,second][endpoint] for s in run.assign()]
            tests.append(dict(first=first,second=second,endpoint=endpoint,**sign(delta)))
    return origins,summary,tests


def describe(origins,types):
    """Descriptive contrasts only. Pairs have different common doses under the two rules."""
    lookup={(r["seed"],r["branch"]):r for r in origins}
    contrasts=[]
    for seed in run.assign():
        row={"seed":seed}
        for method in METHODS:
            a,b=(lookup[seed,method+suffix] for suffix in ("_tie","_unequal"))
            row[method+"_dose"]=a["applied"]
            for key in ("decisions","survived","live","births","direct_loss"):
                # Orient the outcome deltas so positive means the tied arm fared worse.
                sign=1 if key=="direct_loss" else -1
                row[method+"_"+key]=sign*(a[key]-b[key])
        for key in ("decisions","survived","live","births","direct_loss"):
            row["type_minus_count_"+key]=row["type_"+key]-row["count_"+key]
        contrasts.append(row)
    totals=defaultdict(list)
    for r in types:
        if 1<=r["arm"]<=4:
            totals[r["arm"],r["real"],r["other"]].append(r)
    directions=[]
    for (arm,before,after),rows in sorted(totals.items()):
        group={k:sum(r[k] for r in rows) for k in ("candidates",*run.EFFECT)}
        n=group["applied"]
        loss=group["original"]-group["revised"]
        directions.append(dict(branch=run.ARMS[arm],real=before,other=after,**group,direct_loss=loss,
                               loss_per_change=Fraction(loss,n) if n else None))
    return contrasts,directions


def tables(data,raw=None):
    windows,types,states=import_raw(raw) if raw else compact(data)
    episodes=validate(windows,types,states)
    origins,summary,tests=summarize(episodes)
    contrasts,directions=describe(origins,types)
    files={}
    for name,rows in (("windows",windows),("transitions",types)):
        files.update({k.replace("entered",name):v for k,v in parent.split(render(rows))})
    files.update({name+".csv":render(rows) for name,rows in (("episodes",episodes),("origins",origins),
                                                           ("summary",summary),("tests",tests),
                                                           ("contrasts",contrasts),("directions",directions))})
    receipt=dict(origins=19,fields=57,technical=6,arms=285,windows=len(windows),transitions=len(types),
                 plan_sha256=sha256((HERE/"PLAN.md").read_bytes()).hexdigest(),
                 files={k:sha256(v).hexdigest() for k,v in files.items()})
    files["records.json"]=(json.dumps(receipt,indent=2)+"\n").encode()
    return files


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--alt",type=Path)
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    if bool(args.raw)!=bool(args.alt) or (args.write and not args.raw):
        cli.error("provide both --raw and --alt to verify a run or write data")
    run.assign(args.archive)
    if args.raw:
        parent.compare_alt(args.alt,args.raw)
    files=tables(args.data,args.raw)
    parent.f.compare(files,args.data,args.write)
    print("Verified 285 matched-study trajectories, six earlier controls and ten paired tests.")
    print(files["tests.csv"].decode(),end="")


if __name__=="__main__":
    main()
