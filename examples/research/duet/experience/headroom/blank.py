"""Reconstruct the physical ancestry of one selected unlinked delay."""
import argparse
from collections import Counter
import csv
from itertools import combinations
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.headroom import analyze as a, lineage, run

require = run.require
KEY = (4140601961,"blank")
AGENTS = lineage.AGENT + ["negative","positive"]
HISTORY = "copy child tick side parent source previous width resize point before after".split()


def read(path, names):
    with path.open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==names,"ancestry header")
        for record in reader:
            yield dict(zip(names,record,strict=True))


def winner(rows, base, history, age=12):
    values = [0]*len(rows)
    for lag in range(min(age,12)-1,-1,-1):
        sign = 1 if history & (1<<lag) else -1
        values = [max(-1023,min(1023,sensor*sign+sum(values[j]*w for j,w in edges)))
                  for sensor,edges,_ in rows]
    scores = list(base)
    for x,(_,_,motor) in zip(values,rows,strict=True):
        for i,v in enumerate(motor):
            scores[i] += 96*v*lineage.sign(x)
    return scores.index(max(scores))


def pair(rows, base, history):
    return winner(rows,base,history & ~(1<<6)),winner(rows,base,history | (1<<6))


def choose(folder, t):
    final = t["source",24]
    total = a.source(t)
    eligible,seen = {},set()
    power = wide = deep = 0
    for raw in read(folder/"agents.csv",AGENTS):
        uid,age,word,action,depth,copies,base = lineage.unpack(raw)
        require(uid not in seen and 1<=uid<=256+total["births"] and not any(tags for _,tags in copies),
                "agent identity or tagged allele")
        seen.add(uid)
        rows,d = lineage.express(copies,"full")
        require(depth==d and winner(rows,base,word,age)==action, "original decision or depth")
        power += len(rows)
        wide += len(rows)>=7
        deep += d>=7
        signs = int(raw["negative"]),int(raw["positive"])
        if age>=12:
            require(pair(rows,base,word)==signs and (d>=7 or signs[0]==signs[1]), "sign mismatch")
            eligible[uid] = (age,word,action,copies,base,signs)
        else:
            require(signs==(-1,-1), "short memory")
    require((len(seen),power,wide,deep)==tuple(final[k] for k in ("active","power","wide","deep")),
            "blank pre-shock census")
    require(eligible, "no eligible animal")
    favorable = [uid for uid,(*_,(n,p)) in eligible.items() if p==5 and n!=5]
    uid = min(favorable or eligible)
    return len(eligible),len(favorable),uid,eligible[uid]


def length(n):
    return n*(n+9)


def rebuild(events, side, uid, birth, expected):
    require(events and 1<=events[0]["parent"]<=256,"missing founder")
    current = (events[0]["parent"],events[0]["source"])
    counts = dict(copy=side,founder=current[0],source=current[1],steps=len(events),
                  proposals=0,applicable=0,changes=0,additions=0,deletions=0)
    prior = 0
    bases,origins = [],[]
    for v in events:
        n,w,draw,k = (v[x] for x in ("previous","width","resize","point"))
        require((v["parent"],v["source"])==current and v["copy"]==side and
                256<v["child"]<=uid and v["child"]>v["parent"] and
                0<=prior<v["tick"]<=birth and v["source"] in (0,1) and v["side"] in (0,1),
                "broken inheritance")
        require(0<=n<=12 and length(n)==len(bases) and 0<=draw<1024 and
                w==min(12,max(0,n+int(draw<24)-int(24<=draw<48))), "invalid resize")
        old,new = v["before"],v["after"]
        require(-2<=k<len(bases) and (k==-1 or (k==-2)==(n==0)), "invalid proposal")
        counts["proposals"] += k!=-1
        if k>=0:
            counts["applicable"] += 1
            require(bases[k]==old and new in (max(-3,old-1),min(3,old+1)),"invalid edit")
            counts["changes"] += old!=new
            if not old and new:
                origins[k] = (v["child"],v["tick"],v["side"])
            if not new:
                origins[k] = None
            bases[k] = new
        else:
            require(old==new==0,"inactive proposal")
        if w>n:
            counts["additions"] += 1
            bases.extend([0]*(length(w)-length(n)))
            origins.extend([None]*(length(w)-length(n)))
        elif w<n:
            counts["deletions"] += 1
            del bases[length(w):]
            del origins[length(w):]
        prior,current = v["tick"],(v["child"],v["side"])
    require((current,prior)==((uid,side),birth) and bases==expected,"ancestral strand differs")
    require(all(bool(x)==bool(tag) for x,tag in zip(bases,origins,strict=True)), "origin tracking")
    counts.update(width=w,nonzero=sum(bool(x) for x in bases))
    return counts,origins


def paths(rows):
    for path in combinations(range(len(rows)),7):
        terminal = rows[path[-1]][2]
        if (rows[path[0]][0] and len(set(terminal))>1 and
                all(dict(rows[j][1]).get(i) for i,j in zip(path,path[1:]))):
            yield path


def components(path):
    yield "sensor",path[0],path[0]
    for i,j in zip(path,path[1:]):
        yield "edge",i,j
    yield "motor",path[-1],path[-1]


def addresses(key):
    kind,i,j = key
    start = length(j)
    if kind=="sensor":
        return [start]
    if kind=="edge":
        return [start+9+2*i]
    return [start+2+k for k in range(7)]


def remove(copies, key):
    changed = []
    for strand,_ in copies:
        edited = strand[:]
        for k in addresses(key):
            if k<len(edited):
                edited[k] = 0
        changed.append((edited,{}))
    return lineage.express(changed,"full")[0]


def save(path, names, records):
    with path.open("x",newline="") as dst:
        writer = csv.DictWriter(dst,fieldnames=names.split(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def reduce_case(folder, out, t):
    eligible,favorable,uid,target = choose(folder,t)
    age,word,action,copies,base,(negative,positive) = target
    rows,depth = lineage.express(copies,"full")
    events = [[],[]]
    distinct = {}
    for raw in read(folder/"history.csv",HISTORY):
        v = {k:int(x) for k,x in raw.items()}
        require(v["copy"] in (0,1),"invalid final strand")
        events[v["copy"]].append(v)
        key = v["child"],v["side"]
        value = tuple(v[k] for k in HISTORY[1:])
        require(distinct.setdefault(key,value)==value, "inconsistent shared ancestry")
    histories,marks = zip(*(rebuild(events[i],i,uid,57600-age,copies[i][0]) for i in [0,1]))
    routes = list(paths(rows))
    use = Counter(key for path in routes for key in components(path))
    require(routes or negative==positive, "switch without a structural path")
    details,contributors = [],[]
    for key,count in use.items():
        name,i,j = key
        n,p = pair(remove(copies,key),base,word)
        details.append(dict(kind=name,start=i,end=j,paths=count,negative=n,positive=p))
        for index in addresses(key):
            for side,(strand,_) in enumerate(copies):
                if index<len(strand) and strand[index]:
                    ancestor,tick,slot = marks[side][index]
                    contributors.append(dict(kind=name,start=i,end=j,address=index,
                                             copy=side,value=strand[index],child=ancestor,
                                             tick=tick,side=slot))
    out.mkdir(parents=True,exist_ok=True)
    a.write(out/"subject.csv",[dict(eligible=eligible,favorable=favorable,uid=uid,age=age,
            history=word,action=action,depth=depth,negative=negative,positive=positive,
            paths=len(routes),components=len(use),transmissions=len(distinct))])
    a.write(out/"strands.csv",histories)
    save(out/"paths.csv"," ".join(f"unit{i}" for i in range(7)),
         [{f"unit{i}":k for i,k in enumerate(path)} for path in routes])
    save(out/"components.csv","kind start end paths negative positive",details)
    save(out/"contributors.csv","kind start end address copy value child tick side",contributors)


def source(root):
    data = a.read(root/"panel.csv")
    require([k for k in run.CASES if k[1]=="blank" and a.source(data[k])["hard"]]==[KEY],
            "selection differs from observed blank survivor")
    return lineage.check_path(data,KEY,root/"blank")


def verify(root):
    folder = root/"blank"
    t = source(root)
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)
        reduce_case(folder,out,t)
        raw = {"agents.csv","history.csv","panel.csv"}
        files = a.manifest(folder)
        require({k:v for k,v in files.items() if k not in raw}==a.manifest(out),
                "changed blank ancestry output")


def simulate(root):
    folder = root/"blank"
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/"blank"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                        "-O3", HERE/"blank.cpp", "-o", exe],check=True)
        result = subprocess.run([exe, folder/"agents.csv", folder/"history.csv"],
                                input=f"{KEY[0]}\n".encode(),stdout=subprocess.PIPE,check=True)
        (folder/"panel.csv").write_bytes((",".join(run.HEADER)+"\n").encode()+result.stdout)
    t = source(root)
    print("Reproduced 28 intact windows for",KEY,flush=True)
    reduce_case(folder,folder,t)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    if args.check:
        verify(args.root)
    else:
        simulate(args.root)
