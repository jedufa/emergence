"""One isolated score probe per substitution and living endpoint agent."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import sys
import zlib

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.origin_link.no_new.census import verify as census
from examples.research.duet.experience.origin_link.trace import require, sign

PHASES = ("hard","frozen")
GROUPS = ("under_two","equal","different")
# One-based destination lag, then the lag supplying the replacement.
PROBES = {"C_to_B":(3,2), "D_to_E":(4,5), "F_to_E":(6,5)}
CHANGES = ("unequal","vector","contrast","sign_change","flip")
COUNTS = ("n","young","narrow","eligible","real_clip","probe_clip",*CHANGES,
          "common",*("common_"+k for k in CHANGES),"common_match","common_match_vector")
TABLE = HERE/"counts.csv"
# Exploratory comparison with the exceptional all-row C-to-B continuation.
TERMS = HERE.parents[3]/"filters/inheritance/outputs/exceptions/terms.csv"
SIGNATURE = tuple((tuple(map(int,r["oriented"].split())),int(r["weight"]))
                  for r in census.read(TERMS))
require(len(SIGNATURE)==6, "reference readout")


def design(raw=None):
    records = list(census.design(raw))
    seeds = {key["seed"] for key,_ in records if key["phase"] in PHASES}
    require(len(seeds)==12 and Counter(key["phase"] for key,_ in records
            if key["phase"] in PHASES)=={"hard":10,"frozen":12}, "endpoint set")
    for key,ref in records:
        if key["seed"] in seeds and key["phase"] in ("source",*PHASES):
            yield key,ref


def frame(raw,key,ref):
    s,p,n = key["seed"],key["phase"],key["living"]
    blob = zlib.decompress((raw/"snapshots"/f"{s}.{p}.z").read_bytes())
    require(len(blob)==int(ref["bytes"]) and sha256(blob).hexdigest()==ref["sha256"],
            "frame hash mismatch")
    h = unpack_from("<19Q",blob)
    require((h[13],h[15],h[17])==(s,int(ref["births"]),int(ref["native_mutations"]))
            and 256+h[15]-h[16]==n, "native counters")
    people = census.a.census(blob,57600 if p=="source" else 72000,n)
    material = Counter(t for pair,*_ in people.values() for t in pair)
    require(len(material)==int(ref["distinct_strands"]) and sum(material.values())==2*n,
            "strand census")
    return people,material


def scores(g,width,hist,stored=None):
    """Keep actual saturation at every update. Only the last width inputs can matter."""
    units = census.a.unroll(g,width,hist)
    state = census.a.t.reconstruct(g,width,hist[:width])
    require(tuple(u.actual for u in units)==state and (stored is None or state==stored),
            "clipped recurrence or actual state mismatch")
    votes = tuple(96*sum(sign(x)*g["motor",i,k] for i,x in enumerate(state)) for k in range(7))
    delta = votes[0]-votes[5]
    require(sum(u.score for u in units)==delta, "score contrast")
    match = width==6 and tuple((u.oriented,abs(u.gain)) if u.gain else None
                              for u in units)==SIGNATURE
    return votes,delta,any(u.saturated for u in units),match


def observe(pair,state,age,hist,table):
    require(len(hist)==min(6,age), "balance history length")
    width = len(state)
    group = "under_two" if age<2 else "equal" if hist[0]==hist[1] else "different"
    g = census.expressed(pair)
    votes,delta,clipped,match = scores(g,width,hist,state)
    for name,(dst,src) in PROBES.items():
        counts = table[group,name]
        counts["n"] += 1
        if age<max(dst,src):
            counts["young"] += 1
            continue
        trial = list(hist)
        trial[dst-1] = hist[src-1]
        new,contrast,probe_clip,same = scores(g,width,trial)
        require(same==match, "structure changed in replay")
        if width<dst:
            require(votes==new, "short network changed")
            counts["narrow"] += 1
            continue
        counts["eligible"] += 1
        counts["real_clip"] += clipped
        counts["probe_clip"] += probe_clip
        events = dict(unequal=hist[dst-1]!=hist[src-1],vector=votes!=new,
                      contrast=delta!=contrast,sign_change=sign(delta)!=sign(contrast),
                      flip=delta*contrast<0)
        require(not events["vector"] or events["unequal"], "identical input changed scores")
        counts.update(events)
        if width>=6 and age>=6:
            counts["common"] += 1
            counts["common_match"] += match
            counts["common_match_vector"] += match and events["vector"]
            counts.update({"common_"+k:v for k,v in events.items()})


def regenerate(raw):
    for key,ref in design(raw):
        people,material = frame(raw,key,ref)
        if key["phase"]=="source":
            seed, entry = key["seed"], set(material)
            continue
        outside = sum(k for t,k in material.items() if t not in entry)
        require(key["seed"]==seed and outside==int(ref["outside_source"]) and
                (key["phase"]!="frozen" or not outside), "entry strand membership")
        table = {(group,name):Counter() for group in GROUPS for name in PROBES}
        for agent in people.values():
            observe(*agent,table)
        for (group,name),counts in table.items():
            yield dict(seed=seed,phase=key["phase"],living=key["living"],group=group,probe=name,
                       **{k:counts[k] for k in COUNTS})


def reference_check():
    """The selected C-to-B branch and the true-input frozen branch share one origin."""
    baseline = ("3869184017","3869184017","intact")
    altered = ("3869184017","3820034805","all")
    def key(r):
        return r["seed"],r["field"],r["subset"]
    digests = {key(r):r["sha256"] for r in census.read(TERMS.parent/"episodes.csv")}
    original, = [r for r in census.read(census.DATA/"states.csv")
                 if r["seed"]==baseline[0] and r["phase"]=="frozen"]
    require(original["sha256"]==digests[baseline], "reference branch")
    strands = list(census.read(TERMS.parent/"strands.csv"))
    left,right = [{r["sequence"] for r in strands if key(r)==case} for case in (baseline,altered)]
    require(len(left)==int(original["distinct_strands"]) and len(right)==1 and left.isdisjoint(right),
            "terminal sequence comparison")


def check_table():
    reference_check()
    observed = iter(census.read(TABLE))
    records = []
    for key,_ in design():
        if key["phase"]=="source":
            continue
        living = key["living"]
        size = 0
        for group in GROUPS:
            parts = {}
            for name in PROBES:
                r = next(observed)
                require([r[k] for k in ("seed","phase","living","group","probe")]==
                        [str(key["seed"]),key["phase"],str(living),group,name], "row identity")
                v = {k:int(r[k]) for k in COUNTS}
                parts[name] = v
                records.append(dict(seed=key["seed"],phase=key["phase"],group=group,probe=name,**v))
                require(min(v.values())>=0 and v["young"]+v["narrow"]+v["eligible"]==v["n"],
                        "missing or repeated eligibility")
                require(max(v["real_clip"],v["probe_clip"])<=v["eligible"] and
                        (group!="under_two" or v["young"]==v["n"]), "history coverage")
                # Both the common set and its complement must obey the same nesting.
                common = [v["common"],*(v["common_"+k] for k in CHANGES)]
                full = [v["eligible"],*(v[k] for k in CHANGES)]
                require(v["common_match_vector"]<=min(v["common_vector"],v["common_match"])
                        and v["common_vector"]-v["common_match_vector"]<=v["common"]-v["common_match"],
                        "reference readout counts")
                for seq in (common,[x-y for x,y in zip(full,common,strict=True)]):
                    require(all(x>=y for x,y in zip(seq,seq[1:])) and seq[-1]>=0, "change hierarchy")
            c,d,f = parts.values()
            require(len({v["n"] for v in parts.values()})==1 and
                    c["young"]<=d["young"]<=f["young"] and
                    c["eligible"]>=d["eligible"]>=f["eligible"] and
                    c["common"]==d["common"]==f["common"]==f["eligible"] and
                    c["common_match"]==d["common_match"]==f["common_match"] and
                    c["real_clip"]>=d["real_clip"]>=f["real_clip"], "nested ages or widths")
            size += c["n"]
        require(size==living, "absent age group")
    require(next(observed,None) is None, "extra measurements")
    return records


def summarize(rows):
    for phase in PHASES:
        panel = [r for r in rows if r["phase"]==phase]
        print(phase, "under two readings",sum(r["n"] for r in panel
                                             if r["probe"]=="C_to_B" and r["group"]=="under_two"))
        print("Group, probe, eligible, unequal inputs, vector, contrast, sign, strict flip")
        for group in ("equal","different","combined"):
            for name in PROBES:
                selected = [r for r in panel if r["probe"]==name and
                            (group=="combined" or r["group"]==group)]
                print(group,name,*(sum(r[k] for r in selected) for k in ("eligible",*CHANGES)))
        print("With six readings and width six, by probe in the same order")
        for name in PROBES:
            selected = [r for r in panel if r["probe"]==name]
            columns = ["common",*("common_"+k for k in CHANGES)]
            print(name,*(sum(r[k] for r in selected) for k in columns))
        print("Six-row signature and F to E vector changes within it",
              *(sum(r[k] for r in panel if r["probe"]=="F_to_E")
                for k in ("common_match","common_match_vector")))
        print("Seeds with any F to E vector change",
              sorted({r["seed"] for r in panel if r["probe"]=="F_to_E" and r["vector"]}))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path,help="complete primary no_new run.py output")
    args = cli.parse_args()
    if args.raw:
        require(census.encoded(list(regenerate(args.raw)))==TABLE.read_bytes(),"different probe counts")
        print("Recomputed all counts from the original living states and checked entry material.")
    else:
        print("Checking published counts only. Supply --raw to recompute from states.")
    summarize(check_table())
