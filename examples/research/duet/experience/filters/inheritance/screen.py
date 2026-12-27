"""Reconstruct the archived census and test named physical encodings in SCREEN.md."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.filters import analyze as a
from examples.research.duet.experience.origin_link.trace import layout, sign, require

SEED = 4082144908
SOURCE = "abd39bf5f4a7ebd30e2951685c7ebb69e1ffbac1539fd6e517c56326fcdd6c94"
MODES = ("base", "I", "R", "N", "IR", "IN", "repair", "invert", "sham")
PHYSICAL = layout(6)
INDEX = {x:i for i,x in enumerate(PHYSICAL)}


def grid(values):
    return [(x,y,z,y,y,y) for x,y,z in product(values, repeat=3)]


MATURE = grid((1,26,30,34,1023)) + [
    (x,y)*3 for x,y in ((1,1023),(1023,1),(1023,1023),(30,30),(26,34),(34,26),(1,1),(1023,30))]
STRESS = grid((1,1023,1024,32767))
EARLY = [(), (30,), (26,30), (34,30)]


def expressed(pair):
    return a.t.express([a.t.Material(n,dict(zip(layout(n),v,strict=True)),{}) for n,v in pair])


def population(raw):
    require(sha256(raw).hexdigest()==SOURCE, "unexpected origin")
    census = a.census(raw,57600,512)
    for uid,(pair,h,age,hist) in sorted(census.items()):
        g = expressed(pair)
        units = a.unroll(g,len(h),hist)
        require(tuple(u.actual for u in units)==h==a.t.reconstruct(g,len(h),hist), "entry recurrence")
        gap = [i for i,u in enumerate(units) if u.gain and u.oriented==a.GAP]
        others = [(i,u.oriented) for i,u in enumerate(units)
                  if u.gain and u.oriented in (a.RISE,a.reverse(a.RISE))]
        if gap:
            require(gap==[2] and others in ([],[(1,(-1,1))]), "unexpected carrier")
            require([u.taps for u in units[:3]]==[(1,),(1,-1),(1,0,-1)], "different first rows")
        yield uid, pair, age, hist, "joint" if gap and others else "gap" if gap else "other"


def difference(before,after):
    edits = []
    for side,((n,old),(m,new)) in enumerate(zip(before,after,strict=True)):
        require(n==m and len(old)==len(new)==len(layout(n)),"width")
        for idx,(x,y) in enumerate(zip(old,new,strict=True)):
            require(-3<=x<=3 and -3<=y<=3, "allele range")
            if x!=y:
                edits.append((side,idx,x,y))
    return edits


def cost(edits,side):
    return sum(abs(x-y) for s,_,x,y in edits if s==side)


def encode(pair,kind,mode):
    """Keep the original coordinates and allele bounds. No expression-time intervention."""
    require(mode in MODES,"unknown encoding")
    if mode=="base" or kind=="other":
        return pair
    g = expressed(pair)
    new = [(n,list(v)) for n,v in pair]
    if mode=="sham":
        target = difference(pair,encode(pair,kind,"IR"))
        for side,(n,v) in enumerate(new):
            todo = cost(target,side)
            for k,loc in enumerate(layout(n)):
                if loc[0]=="rank" or (loc[0]=="edge" and loc[1]<=loc[2]):
                    step = min(3+abs(v[k]),todo)
                    v[k] += step if v[k]<0 else -step
                    todo -= step
            if todo:
                return None
    else:
        for n,v in new:
            if mode in ("I","IR","IN","repair","invert") and n>=3:
                v[INDEX["input",2]] = v[INDEX["edge",2,0]] = 0
            if kind!="joint" or n<2:
                continue
            if mode in ("R","N","IR","IN","repair"):
                for k in range(7):
                    v[INDEX["motor",1,k]] *= 0 if mode.endswith("N") else -1
            if mode=="invert":
                for loc in [("input",1),("edge",1,0)]+[("edge",i,1) for i in range(2,n)]:
                    v[INDEX[loc]] *= -1
        if mode=="repair":
            for i in range(3,max(n for n,v in pair)):
                goal = sign(g["edge",i,1])+sign(g["edge",i,2])
                if abs(goal)>1:
                    return None
                k = INDEX["edge",i,1]
                old = [v[k] if n>i else 0 for n,v in new]
                domain = [range(-3,4) if n>i else (0,) for n,v in new]
                _,best = min((sum(abs(a-b) for a,b in zip(u,old)),u)
                             for u in product(*domain) if sign(sum(u))==goal)
                for (n,v),value in zip(new,best):
                    if n>i:
                        v[k] = value
    return [(n,tuple(v)) for n,v in new]


@lru_cache(maxsize=16000)
def replay(wiring,hist):
    h = (0,)*len(wiring)
    for x in reversed(hist):
        h = tuple(max(-1023,min(1023,s*x+sum(w*h[j] for j,w in edges)))
                  for s,edges in wiring)
    return h


def circuit(pair):
    g = expressed(pair)
    n = max(k for k,_ in pair)
    wires = tuple((sign(g["input",i]),tuple((j,sign(g["edge",i,j]))
                   for j in range(i) if g["edge",i,j])) for i in range(n))
    out = tuple(tuple(g["motor",i,k] for k in range(7)) for i in range(n))
    return wires,out


def contributions(net,hist,kind,mode="base"):
    wires,out = net
    h = list(replay(wires,hist))
    if len(hist)>=3 and mode not in ("base","sham"):
        if mode in ("IR","IN","I","repair","invert"):
            h[2] = replay(wires,(hist[1],*hist[1:]))[2]
        if kind=="joint" and mode!="I":
            if mode in ("N","IN"):
                h[1] = replay(wires,(hist[1],*hist[1:]))[1]
                require(h[1]==0 or hist[1]>1023,"neutral residual below clamp")
            else:
                h[1] *= -1
    return tuple(tuple(96*sign(x)*v for v in m) for x,m in zip(h,out,strict=True))


def scores(c):
    return tuple(map(sum,zip(*c)))


def compare(uid,kind,mode,before,after,group,histories):
    c = Counter()
    for hist in histories:
        target = contributions(before,hist,kind,mode)
        ir = contributions(before,hist,kind,"IR")
        result = contributions(after,hist,kind)
        d = tuple(abs(x-y) for x,y in zip(scores(result),scores(target)))
        c["errors"] += any(d)
        c["ir_errors"] += scores(result)!=scores(ir)
        c["unit_errors"] += result!=target
        c["side_effects"] += result[3:]!=target[3:] or result[0]!=target[0]
        c["max_error"] = max(c["max_error"],max(d))
        for k,v in enumerate(d):
            c[f"a{k}"] += bool(v)
        if mode in ("base","sham"):
            require(result==target,"control changed")
        if mode=="repair" and group=="grid":
            require(target==result,"compensation failed inside bound")
    return dict(uid=uid,kind=kind,mode=mode,group=group,probes=len(histories),**c)


def save(path,rows):
    with path.open("x",newline="") as out:
        w = csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(raw,out):
    out.mkdir()
    people,plans,probes = [],[],[]
    for uid,pair,age,hist,kind in population(raw):
        people.append(dict(uid=uid,age=age,width0=pair[0][0],width1=pair[1][0],kind=kind))
        if kind=="other":
            continue
        before = circuit(pair)
        for mode in MODES:
            after = encode(pair,kind,mode)
            changes = difference(pair,after) if after is not None else []
            plans.append(dict(uid=uid,kind=kind,mode=mode,feasible=int(after is not None),
                              sites0=sum(s==0 for s,*_ in changes),sites1=sum(s==1 for s,*_ in changes),
                              steps0=cost(changes,0),steps1=cost(changes,1),
                              changes=" ".join(f"{s}.{k}.{x}.{y}" for s,k,x,y in changes)))
            if after is None:
                continue
            net = circuit(after)
            require(replay(net[0],hist)==a.t.reconstruct(expressed(after),len(net[0]),hist),"reading")
            for group,hs in (("grid",MATURE),("stress",STRESS),("early",EARLY),("entry",[hist])):
                probes.append(compare(uid,kind,mode,before,net,group,hs))
    require(Counter(x["kind"] for x in people)==dict(joint=191,gap=1,other=320),"entry labels")
    save(out/"entry.csv",people)
    save(out/"doses.csv",plans)
    save(out/"probes.csv",probes)
    for kind,mode in product(("joint","gap"),MODES):
        block = [x for x in probes if x["kind"]==kind and x["mode"]==mode]
        print(kind,mode,*(sum(v["errors"]==0 for v in block if v["group"]==g)
                         for g in ("grid","stress","early","entry")),len(block)//4,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path,help="raw frame or archived .source.z")
    cli.add_argument("out",type=Path)
    opt = cli.parse_args()
    raw = opt.source.read_bytes()
    run(zlib.decompress(raw) if opt.source.suffix==".z" else raw,opt.out)
