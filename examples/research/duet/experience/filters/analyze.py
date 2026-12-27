"""Descriptive energy filters and their rest-minus-gather votes in saved W32 states."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import gcd
from pathlib import Path
from struct import unpack_from
import sys
import tempfile
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import follow, long_analysis
from examples.research.duet.experience.origin_link import cohort, trace as t, validation
from examples.research.duet.experience.origin_link.trace import clip, require, sign, write

# A is the latest balance. Exact matches include the sign of the motor contrast.
OLDER=(0,-1,1)
CURVE=(1,-2,1)
GAP=(-1,0,1)
RISE=(1,-1)
TARGETS=(OLDER,CURVE,GAP)
PATTERNS=dict(older=OLDER,curve=CURVE,gap=GAP,rise=RISE)
LAGS="ABCDEF"
LIMIT=1023


def trim(v):
    while v and v[-1]==0:
        v=v[:-1]
    return v


def primitive(v):
    scale=gcd(*v) or 1
    return tuple(x//scale for x in v)


def offset_free(v):
    return len(v)==3 and v[2]>0 and sum(v)==0


def encode(v):
    return " ".join(map(str,v)) or "0"


@dataclass(frozen=True)
class Unit:
    taps: tuple     # Raw coefficients of latest balance first, before clipping.
    upstream: int   # Largest one-sided norm among all strict ancestors.
    bound: int      # Same, including this unit.
    gain: int       # Signed rest minus gather, before the common gain of 96.
    actual: int
    linear: int
    saturated: bool # Any clamp on a contributing path in the observed replay.

    @property
    def oriented(self):
        require(self.gain,"unoriented motor")
        return tuple(sign(self.gain)*x for x in self.taps)

    @property
    def score(self):
        return 96*self.gain*sign(self.actual)


def unroll(g,n,history):
    """Expand simultaneous delayed edges, also evaluating the clipped recurrence."""
    require(0<=n<=6 and len(history)<=6 and all(0<=x<=32767 for x in history),
            "unsupported width or readings")
    inputs=[sign(g["input",i]) for i in range(n)]
    parents=[[(j,sign(g["edge",i,j])) for j in range(i) if g["edge",i,j]]
             for i in range(n)]
    actual=[0]*n
    sat=[False]*n
    for x in reversed(history):
        values=[a*x+sum(w*actual[j] for j,w in edges)
                for a,edges in zip(inputs,parents,strict=True)]
        actual=[clip(v,LIMIT) for v in values]
        sat=[abs(v)>LIMIT or any(sat[j] for j,_ in edges)
             for v,edges in zip(values,parents,strict=True)]

    units=[]
    maximum=max(history,default=0)
    for i,edges in enumerate(parents):
        taps=[inputs[i]]+[0]*i
        for j,w in edges:
            for lag,c in enumerate(units[j].taps,1):
                taps[lag]+=c*w
        # A nonnegative balance never simultaneously maximizes terms of opposite signs.
        upstream=max((units[j].bound for j,w in edges),default=0)
        bound=max(upstream,sum(c for c in taps if c>0),-sum(c for c in taps if c<0))
        linear=sum(c*x for c,x in zip(taps,history))
        require(maximum*bound>LIMIT or not sat[i],"false nonclipping certificate")
        require(sat[i] or linear==actual[i],"linear reconstruction")
        require(maximum*upstream>LIMIT or sign(linear)==sign(actual[i]),"sign bound")
        gain=g["motor",i,0]-g["motor",i,5]
        units.append(Unit(trim(tuple(taps)),upstream,bound,gain,actual[i],linear,sat[i]))
    return units


def census(raw,step,active):
    """Cross-check the observer recording against native IDs, ages and balances."""
    agents=t.snapshot(raw)
    require(unpack_from("<Q",raw,8)[0]==step and
            unpack_from("<Q",raw,24)[0]==len(agents)==active,"tick or active count")
    ids=unpack_from("<512Q",raw,32000)
    bits=unpack_from("<16I",raw,31936)
    for slot,uid in enumerate(ids):
        if not (bits[slot//32]>>(slot%32))&1:
            continue
        _,_,age,h=agents[uid]
        require(age==unpack_from("<H",raw,26816+2*slot)[0] and
                (h[0] if h else 30)==unpack_from("<h",raw,24768+2*slot)[0],"native age/balance")
    return agents


def frames(root,entrants):
    def register(panel,seed,active,deep,surviving):
        if active:
            entrants[panel,seed]=dict(panel=panel,seed=seed,living=active,deep=deep,survivors=surviving)

    # Disclosure cohort. Use both censuses for every history selected by cohort.py.
    with (root/"cohort/res/censuses.csv").open(newline="") as src:
        data=list(csv.DictReader(src))
    require([(int(r["seed"]),r["arm"],r["at"]) for r in data]==
            [(s,a,k) for s,a in cohort.KEYS for k in validation.LABELS],"cohort order")
    selected={cohort.name((r["seed"],r["arm"])) for r in data if int(r["deep"])}
    cases=root/"cohort/cases"
    require(selected=={p.name for p in cases.iterdir()},"cohort coverage")
    for record in data:
        seed,arm,at=int(record["seed"]),record["arm"],record["at"]
        if arm==validation.ARM and at=="source":
            register("original",seed,int(record["living"]),int(record["deep"]),int(record["survivors"]))
        case=cohort.name((seed,arm))
        require(int(record["replayed"])==int(case in selected),"cohort selection")
        if case in selected:
            folder=cases/case
            with (folder/"replay.csv").open(newline="") as src:
                replay=list(csv.DictReader(src))
            r=replay[23 if at=="source" else 27]
            require(int(r["seed"])==seed and (r["phase"],int(r["part"]))==validation.LABELS[at]
                    and (r["arm"],int(r["duration"]))==follow.config(arm)
                    and r["active"]==record["living"] and r["deep"]==record["deep"]
                    and replay[-1]["active"]==record["survivors"],"cohort identity")
            raw=zlib.decompress((folder/(at+".z")).read_bytes())
            key=dict(panel="original",seed=seed,arm=arm,at=at,survivors=int(record["survivors"]))
            ref={k:int(r[k]) for k in ("active","deep","power","start","ticks")}
            yield key,raw,ref,int(record["any"])

    # Descriptive reuse of the prospective repeat. The wider filters are exploratory.
    with (root/"validation/panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==follow.HEADER,"repeat header")
        for seed in validation.SEEDS:
            rows=[next(reader,[]) for _ in follow.SPEC]
            table=long_analysis.validate(seed,validation.ARM,rows)
            source=table[validation.LABELS["source"]]
            register("repeat",seed,source["active"],source["deep"],table[validation.LABELS["end"]]["active"])
            if not any(table[v]["deep"] for v in validation.LABELS.values()):
                continue
            for at,slot in validation.LABELS.items():
                key=dict(panel="repeat",seed=seed,arm=validation.ARM,at=at,
                         survivors=table[validation.LABELS["end"]]["active"])
                raw=zlib.decompress((root/"validation/snapshots"/f"{seed}.{at}.z").read_bytes())
                yield key,raw,table[slot],None
        require(next(reader,None) is None,"trailing repeat records")


def pair_votes(curve,gap,history):
    """Return sign relations among the two outputs and a hypothetical C-B."""
    a,b,c=history[:3]
    d,r=c-b,a-b
    relation=("opposed" if abs(d)<abs(r) else "agree" if abs(d)>abs(r)
              else "one_zero" if d else "both_zero")
    weight=sign(d+r)*curve+sign(d-r)*gap
    return relation,96*weight,sign(weight)==sign(d)


def describe(units):
    """Summarize carriers once and keep separate totals on duplicated outputs."""
    counts=Counter()
    weights=Counter()
    scores=Counter()
    for u in units:
        if u.gain:
            counts[u.oriented]+=1
            weights[u.oriented]+=abs(u.gain)
            scores[u.oriented]+=u.score
    require(sum(scores.values())==sum(u.score for u in units),"vote total")
    return counts,weights,scores


def reverse(v):
    return tuple(-x for x in v)


def net_certified(units):
    """At least one family with a net aligned vote over the entire 0..1023 range."""
    signed=Counter()
    blocked=set()
    for u in units:
        if not u.gain:
            continue
        p=primitive(u.oriented)
        family=p if p in TARGETS else reverse(p)
        if family in TARGETS:
            signed[family]+=(1 if p==family else -1)*abs(u.gain)
            # Clipping the output itself preserves sign. Clipping a parent may not.
            if u.upstream>1:
                blocked.add(family)
    return any(signed[v]>0 and v not in blocked for v in TARGETS)


def wiring(g,index):
    """Retain the complete signed upstream graph, including dormant incoming edges."""
    needed={index}
    rows=[""]*len(LAGS)
    for i in reversed(range(index+1)):
        if i not in needed:
            continue
        edges=[sign(g["edge",i,j]) for j in range(i)]
        needed.update(j for j,w in enumerate(edges) if w)
        rows[i]=encode([sign(g["input",i]),*edges])
    return tuple(rows)


def analyze_frame(key,raw,ref,reference_triangle,tables):
    agents=census(raw,ref["start"]+ref["ticks"],ref["active"])
    common=dict(**key,living=len(agents))
    support=Counter()
    vectors=defaultdict(Counter)
    paths=Counter()
    overlap=Counter()
    joint=Counter()
    maximum=0
    detailed=key["arm"]=="S2400" and key["survivors"]
    for uid,(pair,h,age,history) in sorted(agents.items()):
        g=t.express([t.Material(n,dict(zip(t.layout(n),v,strict=True)),{}) for n,v in pair])
        units=unroll(g,len(h),history)
        require(tuple(u.actual for u in units)==h,"native hidden state")
        high=max(history,default=0)
        maximum=max(maximum,high)
        matches,weights,scores=describe(units)
        deep=cohort.deep(g,len(h))
        triangle=any(cohort.compare(g,p) for p in combinations(range(len(h)),3))
        require(not triangle or OLDER in matches,"isolated triangle not recovered")
        broad=any(offset_free(v) for v in matches)
        require(not broad or deep,"missing structural reach")
        support.update(dict(units=len(units),deep=deep,triangle=triangle,
                            proportional=any(primitive(v)==OLDER for v in matches),
                            canonical=any(v in matches for v in TARGETS),
                            reverse=any(reverse(v) in matches for v in TARGETS),
                            net_certified=net_certified(units),
                            offset_free=broad,joint=bool(matches[CURVE] and matches[GAP]),
                            older_rise=bool(matches[OLDER] and matches[RISE]),
                            full_older=any(u.gain and u.oriented==OLDER and u.bound<=1 for u in units)))
        overlap[tuple(int(v in matches) for v in PATTERNS.values())]+=1
        counts={k:int(bool(matches[v])) for k,v in PATTERNS.items()}
        support.update(counts)
        for v in matches:
            vectors[v]["agents"]+=1
        for i,u in enumerate(units):
            flags=dict(observed_bound=int(high*u.bound<=LIMIT),path_clipped=int(u.saturated),
                       mismatch=int(u.actual!=u.linear),sign_error=int(sign(u.actual)!=sign(u.linear)))
            support.update(flags)
            if not u.gain:
                continue
            support["outputs"]+=1
            v=u.oriented
            vectors[v].update(flags)
            vectors[v].update(dict(units=1,weight=abs(u.gain),full_bound=int(u.bound<=1),
                                   net=u.score,rest=int(u.score>0),gather=int(u.score<0)))
            if v in PATTERNS.values():
                paths[v,i,sign(u.gain),wiring(g,i)]+=1
            if detailed:
                tables["units"].append(dict(**key,uid=uid,index=i,taps=encode(u.taps),
                    oriented=encode(v),gain=u.gain,upstream=u.upstream,bound=u.bound,
                    safe=LIMIT//u.bound if u.bound else None,actual=u.actual,
                    linear=u.linear,score=u.score,**flags))
        if age>=3 and matches[CURVE] and matches[GAP]:
            relation,score,same=pair_votes(weights[CURVE],weights[GAP],history)
            joint[relation,int(score==scores[CURVE]+scores[GAP]),int(same)]+=1
        if detailed:
            row=dict(**key,uid=uid,age=age,triangle=int(triangle),total=sum(scores.values()))
            row.update(zip(LAGS,(*history,0,0,0,0,0,0)))
            for name,v in PATTERNS.items():
                row[name]=matches[v]
                row[name+"_weight"]=weights[v]
                row[name+"_opposite"]=weights[reverse(v)]
                row[name+"_score"]=scores[v]
            tables["agents"].append(row)
    require(ref["power"]==support["units"] and ref["deep"]==support["deep"],"circuit census")
    require(reference_triangle is None or support["triangle"]==reference_triangle,"triangle count")
    require(sum(overlap.values())==len(agents),"carrier masks")
    fields=("units outputs deep triangle older full_older proportional curve gap rise joint older_rise "
            "canonical reverse net_certified offset_free observed_bound path_clipped mismatch sign_error").split()
    tables["census"].append(dict(**common,maximum=maximum,**{k:support[k] for k in fields}))
    for v,values in sorted(vectors.items()):
        tables["vectors"].append(dict(**common,oriented=encode(v),primitive=encode(primitive(v)),
                                      offset_free=int(offset_free(v)),**values))
    for (v,i,orientation,path),count in sorted(paths.items()):
        tables["wiring"].append(dict(**common,oriented=encode(v),index=i,orientation=orientation,
                                    **{"h"+str(j):p for j,p in enumerate(path)},units=count))
    for mask,count in sorted(overlap.items()):
        tables["overlap"].append(dict(**common,**dict(zip(PATTERNS,mask,strict=True)),agents=count))
    for (relation,exact,same),count in sorted(joint.items()):
        tables["pairs"].append(dict(**common,relation=relation,linear_matches=exact,
                                    same_as_older=same,agents=count))


def analyze(inputs,out):
    tables=defaultdict(list)
    entrants={}
    for args in frames(inputs,entrants):
        analyze_frame(*args,tables)

    # Reach of three is necessary to read C. Infer only those zeros for unselected worlds.
    selected={(r["panel"],r["seed"]):r for r in tables["census"]
              if r["at"]=="source" and r["arm"]==validation.ARM}
    for key,r in entrants.items():
        require(key in selected or not r["deep"],"unexamined depth")
        for field in ("triangle","older","curve","gap","canonical","reverse","net_certified","offset_free"):
            r[field]=selected[key][field] if key in selected else 0
            require(r[field]<=r["deep"],"impossible carrier count")
    for item in sorted(entrants.values(),key=lambda r:(r["panel"],-Fraction(r["canonical"],r["living"]),r["seed"])):
        tables["entrants"].append(item)
    out.mkdir(parents=True)
    for name in ("census","vectors","overlap","pairs","agents","units","wiring","entrants"):
        write(out/(name+".csv"),tables[name])


def verify(root):
    with tempfile.TemporaryDirectory() as work:
        result=Path(work)/"res"
        analyze(root.parent/"origin_link",result)
        stored=root/"res"
        require({p.name for p in result.iterdir()}=={p.name for p in stored.iterdir()},"filter tables")
        for path in result.iterdir():
            require(path.read_bytes()==(stored/path.name).read_bytes(),"changed filters "+path.name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="filters directory beside origin_link")
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if args.verify:
        verify(args.root)
    else:
        analyze(args.root.parent/"origin_link",args.root/"res")
