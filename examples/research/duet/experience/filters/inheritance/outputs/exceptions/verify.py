"""Read two selected origins in the frozen output split. Never runs the model."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from struct import pack, unpack_from
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.filters import analyze as a
from examples.research.duet.experience.filters.inheritance.outputs import run
from examples.research.duet.experience.filters.inheritance.screen import expressed
from examples.research.duet.experience.origin_link.no_new.census.verify import DOUBLE, encoded
from examples.research.duet.experience.origin_link import forecast
from examples.research.duet.experience.origin_link.trace import require, sign

MIXED, FULL = 3868900078, 3869184017
FIELD = 3820034805
METRICS = ("distinct", "older", "curve", "gap", "named", "double_older", "both",
           "age_three", "age_six", "checked_rows", "row_errors", "clip_real", "clip_replay",
           "changed_scores", "changed_contrast", "changed_sign")
TERMS = ((1,), (1,-1), a.CURVE, (0,-1,1,-1), (-1,0,1,-1,1), (-1,1,0,-1,2,-1))
WEIGHTS = (4,4,4,4,4,2)
PRIORITY = ("A-B", "E-D", "E-F", "tie")


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def design():
    episodes = read(HERE.parent/"data/episodes.csv")
    require(len(episodes)==240 and run.GROUPS==("intact","all","named","other"), "split plan")
    expected = [(s,f,m) for s in (MIXED,FULL) for f in [s,*run.FIELDS] for m in run.GROUPS]
    chosen = [r for r in episodes if int(r["seed"]) in (MIXED,FULL)]
    for (s,f,m), row in zip(expected, chosen, strict=True):
        require((int(row["seed"]),int(row["field"]),row["subset"])==(s,f,m), "split order")
        n = int(row["live"])
        require(bool(n)==bool(row["sha256"]) and (not n or int(row["ticks"])==14400),
                "split endpoint")
        yield dict(seed=s, field=f, subset=m, live=n, sha256=row["sha256"]), int(row["births"])


def digest(strand):
    width, v = strand
    return sha256(pack("<i",width)+pack(f"<{len(v)}b",*v)).hexdigest()


def frame(path, ref, step, n, seed, births, native):
    data = path.read_bytes()
    require(sha256(data).hexdigest()==ref, "state hash "+path.name)
    h = unpack_from("<19Q", data)
    require((h[13],h[15],h[17])==(seed,births,native) and 256+births-h[16]==n,
            "seed, births or native mutations")
    return a.census(data,step,n)


def fold(taps):
    """C becomes B for scoring when at least three readings exist."""
    return a.trim((taps[0],taps[1]+taps[2],0,*taps[3:])) if len(taps)>=3 else taps


def priority(hist, units, replay, contrast, stats):
    """Compare the inferred rule with actual clipped, weighted score differences."""
    require(tuple(u.oriented for u in units)==TERMS and tuple(abs(u.gain) for u in units)==WEIGHTS,
            "full survivor readout")
    if len(hist)<6:
        return
    A,B,C,D,E,F = hist
    require(A>0 and D>0, "offsets do not cancel")
    r, x, y = A-B, E-D, E-F
    require(contrast == 8*sign(r)+4*sign(x-r)+2*sign(x+y-r), "folded contrast")
    k = next(i for i,v in enumerate((r,x,y,1)) if v)
    require(sign(contrast)==sign((r,x,y,0)[k]), "different priority")
    stats[PRIORITY[k],sign(contrast)] += 1
    named_only = 0
    for i,u in enumerate(units):
        named_only += u.gain*sign(replay[i] if u.oriented in a.TARGETS else u.actual)
        stats["row",i] += sign(replay[i])!=sign(u.actual)
    stats[PRIORITY[k],"named_difference"] += sign(contrast)!=sign(named_only)


def observe(pair, state, hist, mode, totals, stats=None):
    g = expressed(pair)
    n = len(state)
    units = a.unroll(g,n,hist)
    require(tuple(u.actual for u in units)==state, "stored hidden state")
    enough = len(hist)>=3
    altered = (*hist[:2],hist[1],*hist[3:]) if enough else hist
    replay = a.t.reconstruct(g,n,altered)
    other = a.unroll(g,n,altered)
    require(tuple(u.actual for u in other)==replay, "C to B recurrence")
    kinds = {u.oriented for u in units if u.gain}
    require({i for i,v in enumerate(a.TARGETS) if v in kinds}==forecast.recursive(g,n),
            "exact label expansion")
    named = bool(kinds.intersection(a.TARGETS))
    totals.update(dict(older=a.OLDER in kinds,curve=a.CURVE in kinds,gap=a.GAP in kinds,
                       named=named,double_older=DOUBLE in kinds,both=named and DOUBLE in kinds,
                       age_three=enough, age_six=len(hist)==6,
                       clip_real=any(u.saturated for u in units),
                       clip_replay=any(u.saturated for u in other)))
    base, applied = [0]*7, [0]*7
    check = 0
    for i,u in enumerate(units):
        target = bool(u.gain and u.oriented in a.TARGETS)
        change = enough and (mode=="all" or mode==("named" if target else "other"))
        value = replay[i] if change else state[i]
        for j in range(7):
            base[j] += g["motor",i,j]*sign(state[i])
            applied[j] += g["motor",i,j]*sign(value)
        check += u.gain*sign(value)
        if enough and u.gain and (target or u.oriented==DOUBLE) and not change:
            linear = sum(x*y for x,y in zip(u.oriented,hist))
            totals["checked_rows"] += 1
            totals["row_errors"] += sign(linear)!=sign(value*u.gain)
    actual, modified = base[0]-base[5], applied[0]-applied[5]
    require(check==modified and 96*actual==sum(u.score for u in units), "motor sum")
    totals["changed_scores"] += base!=applied
    totals["changed_contrast"] += actual!=modified
    totals["changed_sign"] += sign(actual)!=sign(modified)
    if stats is not None:
        priority(hist,units,replay,modified,stats)
    return named, DOUBLE in kinds


def regenerate(raw):
    episodes, copies, sources = [], [], []
    stats = Counter()
    refs = {int(r["seed"]):r for r in read(run.DATA/"states.csv") if r["phase"]=="source"}
    for row, births in design():
        s,f,m,n = (row[k] for k in ("seed","field","subset","live"))
        root = raw/str(s)
        ref = refs[s]
        if f==s and m=="intact":
            entry = frame(root/"prefix.source",ref["sha256"],57600,int(ref["living"]),s,
                          int(ref["births"]),int(ref["native_mutations"]))
            material = Counter(strand for pair,*_ in entry.values() for strand in pair)
            owners = Counter(strand for pair,*_ in entry.values() for strand in set(pair))
            require(len(material)==int(ref["distinct_strands"]), "entry diversity")
            start = Counter()
            for pair,h,_,hist in entry.values():
                observe(pair,h,hist,"intact",start)
            sources.append(dict(seed=s, live=len(entry), distinct=len(material),
                                **{k:start[k] for k in ("older","curve","gap","named","double_older","both")}))
        scores, terminal, double_owners, named_owners = Counter(), Counter(), Counter(), Counter()
        p = root/f"prefix.{f}.{run.GROUPS.index(m)}"
        require(bool(n)==p.is_file(), "wrong terminal set")
        if n:
            living = frame(p,row["sha256"],72000,n,s,int(ref["births"])+births,int(ref["native_mutations"]))
            for pair,h,_,hist in living.values():
                named,double = observe(pair,h,hist,m,scores,stats if (s,f,m)==(FULL,FIELD,"all") else None)
                terminal.update(pair)
                if double:
                    double_owners.update(pair)
                if named:
                    named_owners.update(pair)
            require(terminal.keys()<=material.keys(), "strand missing at entry")
            key = dict(seed=s,field=f,subset=m)
            for strand in sorted(terminal,key=digest):
                copies.append(dict(**key, sequence=digest(strand), entry=material[strand],
                                   entry_agents=owners[strand], copies=terminal[strand], in_named=named_owners[strand],
                                   in_double=double_owners[strand]))
        scores["distinct"] = len(terminal)
        episodes.append(dict(**row, **{k:scores[k] for k in METRICS}))
    signs = [dict(first=k,negative=stats[k,-1],zero=stats[k,0],positive=stats[k,1],
                  named_difference=stats[k,"named_difference"]) for k in PRIORITY]
    coefficients = [dict(row=i,oriented=a.encode(v),substituted=a.encode(fold(v)),
                         weight=w, changed_sign=stats["row",i])
                    for i,(v,w) in enumerate(zip(TERMS,WEIGHTS,strict=True))]
    return {f"{name}.csv":encoded(table) for name,table in
            (("episodes",episodes),("strands",copies),("source",sources),
             ("priority",signs),("terms",coefficients))}


def check_tables():
    """Reconcile all living and extinct cases, including exact strand multiplicities."""
    reference = {int(r["seed"]):r for r in read(run.DATA.parent/"census/census.csv")
                 if r["phase"]=="source" and r["view"]=="wiring"}
    states = {int(r["seed"]):r for r in read(run.DATA/"states.csv") if r["phase"]=="source"}
    for seed, source in zip((MIXED,FULL),read(HERE/"source.csv"),strict=True):
        prior = reference[seed]
        require(int(source["seed"])==seed and source["live"]==prior["living"] and
                source["distinct"]==states[seed]["distinct_strands"] and
                source["named"]==prior["any_of_three"] and
                all(source[k]==prior[k] for k in ("older","curve","gap","double_older")) and
                int(source["named"])+int(source["double_older"])-int(source["both"])==
                int(prior["any_or_double"]), "source census")
    branches, evidence, owners = {}, {}, {}
    for row in read(HERE/"strands.csv"):
        key = (int(row["seed"]),int(row["field"]),row["subset"])
        seq = row["sequence"]
        require(len(bytes.fromhex(seq))==32 and seq not in evidence.setdefault(key,{}),
                "strand fingerprint")
        count, people = int(row["entry"]), int(row["entry_agents"])
        require(0<people<=count<=2*people and owners.setdefault((key[0],seq),(count,people))==
                (count,people), "entry copy count")
        evidence[key][seq] = tuple(int(row[k]) for k in ("copies","in_named","in_double"))
    sequences = {}
    for (meta,_), row in zip(design(),read(HERE/"episodes.csv"),strict=True):
        require(all(row[k]==str(v) for k,v in meta.items()), "episode identity")
        key = (meta["seed"],meta["field"],meta["subset"])
        n = meta["live"]
        r = {k:int(row[k]) for k in METRICS}
        branches[key] = dict(live=n,**r)
        items = evidence.pop(key,{})
        sequences[key] = set(items)
        require(len(items)==r["distinct"] and all(0<=min(b,c)<=max(b,c)<=a and a>0
                for a,b,c in items.values()), "terminal strand count")
        require([sum(c[i] for c in items.values()) for i in range(3)]==
                [2*n,2*r["named"],2*r["double_older"]], "carrier counts")
        require(all(0<=r[k]<=n for k in METRICS if k not in ("distinct","checked_rows","row_errors"))
                and max(r["older"],r["curve"],r["gap"])<=r["named"]<=r["older"]+r["curve"]+r["gap"]
                and r["both"]<=min(r["named"],r["double_older"])
                and r["named"]+r["double_older"]-r["both"]<=n, "carrier union")
        require(0<=r["row_errors"]<=r["checked_rows"]<=6*r["age_three"]
                and r["age_six"]<=r["age_three"] and
                r["changed_sign"]<=r["changed_contrast"]<=r["changed_scores"]<=r["age_three"],
                "history and score counts")
    require(not evidence, "extra sequence record")
    focal = (FULL,FIELD,"all")
    live = branches[focal]
    require(live["distinct"]==1 and live["curve"]==live["live"] and
            not live["clip_real"]+live["clip_replay"], "focal genome or saturation")
    seq, = sequences[focal]
    print("Full substitution",live["live"],"agents. Sequence",seq,
          "entry copies and carriers",owners[FULL,seq])
    print("Other terminal populations with only that sequence",
          [k for k,s in sequences.items() if k!=focal and s=={seq}])
    for i, row in zip(range(len(TERMS)),read(HERE/"terms.csv"),strict=True):
        require(i==int(row["row"]) and row["oriented"]==a.encode(TERMS[i])
                and row["substituted"]==a.encode(fold(TERMS[i])) and int(row["weight"])==WEIGHTS[i]
                and 0<=int(row["changed_sign"])<=live["age_six"], "priority terms")
    total = differences = 0
    for label,row in zip(PRIORITY,read(HERE/"priority.csv"),strict=True):
        neg,zero,pos,diff = [int(row[k]) for k in ("negative","zero","positive","named_difference")]
        n = neg+zero+pos
        require(label==row["first"] and min(neg,zero,pos,diff)>=0 and diff<=n and
                zero==(n if label=="tie" else 0), "priority bins")
        total += n
        differences += diff
        print(label,n,"agents")
    require(total==live["age_six"], "six-reading coverage")
    print("Sign differences versus named-only scoring in the same histories",differences)
    require(all(not branches[MIXED,f,"all"]["live"] for f in [MIXED,*run.FIELDS]),
            "mixed history full substitution")
    sets = []
    for mode in ("named","other"):
        keys = [(MIXED,f,mode) for f in [MIXED,*run.FIELDS]]
        kinds = set().union(*(sequences[k] for k in keys))
        sets.append(kinds)
        for key in keys:
            r = branches[key]
            require(r["live"]>0 and not r["row_errors"] and r["age_three"]==r["checked_rows"],
                    "partial intervention coverage")
            require((r["named"],r["double_older"])==((0,r["live"]) if mode=="named" else (r["live"],0))
                    and not r["gap"] and r["named"]==r["older"]+r["curve"], "partial outputs")
        print("Mixed origin",mode,"sequence types",len(kinds),
              {v:sum(branches[k][v] for k in keys) for v in ("live","older","curve","double_older","checked_rows")})
    require(not sets[0]&sets[1], "shared final sequence across partial branches")
    print("Shared sequence types between partial branches",len(sets[0]&sets[1]))
    print(len(branches),"branches including",sum(not r["live"] for r in branches.values()),"extinctions")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path,help="primary directory created by outputs/run.py")
    args = cli.parse_args()
    if args.raw:
        for name, blob in regenerate(args.raw).items():
            require((HERE/name).read_bytes()==blob, "raw disagreement "+name)
        print("Verified raw states, hashes, stored histories, substitution signs and strand membership.")
    else:
        print("Checking published tables only. Supply --raw to verify states and signs.")
    check_tables()
