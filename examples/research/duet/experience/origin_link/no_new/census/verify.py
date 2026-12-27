"""Exploratory wiring census of the no-new-mutation panel. No simulations."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from struct import unpack_from
import sys
import zlib

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"data"
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.filters import analyze as a
from examples.research.duet.experience.filters.inheritance.screen import expressed
from examples.research.duet.experience.origin_link import cohort, forecast
from examples.research.duet.experience.origin_link.no_new import frames, run
from examples.research.duet.experience.origin_link.trace import require, sign

DOUBLE = (0, -2, 2)
DELAYED = (0, -1, 0, 1)
NAMED = dict(**a.PATTERNS, double_older=DOUBLE, delayed=DELAYED)
EXTENDED = (*a.TARGETS, DOUBLE)
PROBES = ("gap_rise_eligible", "gap_rise_disagree", "double_eligible", "double_disagree",
          "delayed_eligible", "delayed_changed", "delayed_disagree")


def read(path):
    with path.open(newline="") as src:
        yield from csv.DictReader(src)


def encoded(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def design(raw):
    """Align the three published tables and require exactly the living frames."""
    digest = json.loads((DATA/"records.json").read_text())["files"]
    files = [DATA/"states.csv", DATA/"control.csv"]
    if raw:
        files += [raw/"panel.csv", raw/"control.csv"]
    for path in files:
        h = sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        require(h.hexdigest() == digest[path.name]["sha256"], "evidence digest "+path.name)
    branches = [{k: v if k=="phase" else int(v) for k,v in row.items()}
                for row in read(DATA/"branches.csv")]
    names = frames.check((DATA/"states.csv").read_bytes(), branches)
    if raw:
        require({p.name for p in (raw/"snapshots").iterdir()} == names, "native frame set")
    states = iter(read(DATA/"states.csv"))
    branches = iter(branches)
    for seed, origin in zip(run.SEEDS, read(DATA/"origins.csv"), strict=True):
        require(seed == int(origin["seed"]), "seed order")
        for phase in run.PHASES:
            b = next(branches)
            n = int(origin["at57600" if phase=="source" else phase])
            require((b["seed"],b["phase"],b["end"]) == (seed,phase,n), "endpoint mismatch")
            if phase=="source":
                require(int(origin["deep_entry"])==b["deep_end"], "entry depth")
            else:
                require(b["entered"]==int(origin["at57600"]) and (not n or b["entered"]>0),
                        "entry population")
            if phase in run.FROZEN:
                require(not any(b[k] for k in run.MUTATION) and b["checked_copies"] == 2*b["births"],
                        "frozen transmission")
            if n:
                state = next(states)
                require(phase != "third" and b["ticks"] == (57600 if phase=="source" else 14400),
                        "unexpected living endpoint")
                yield dict(seed=seed, phase=phase, living=n, deep=b["deep_end"]), state
    require(next(states,None) is None and next(branches,None) is None, "trailing evidence")


def replace_fourth(v):
    """Formal full-history coefficients after substituting C for D in scoring."""
    return a.trim((*v[:2], v[2]+v[3], 0, *v[4:])) if len(v)>3 else v


def backward(g, width, fourth):
    """Trace each active output to its inputs, assigning D paths to C if requested."""
    seen = set()
    for i in range(width):
        weight = sign(g["motor",i,0] - g["motor",i,5])
        if not weight:
            continue
        paths = [(i,0,weight)]
        result = [0]*6
        while paths:
            u, lag, k = paths.pop()
            result[2 if fourth and lag==3 else lag] += k*sign(g["input",u])
            for j in range(u):
                edge = g["edge",u,j]
                if edge:
                    paths.append((j,lag+1,k*sign(edge)))
        seen.add(a.trim(tuple(result)))
    return seen


def inspect(g, state, hist, fourth, probes):
    units = a.unroll(g, len(state), hist)
    require(tuple(u.actual for u in units) == state, "hidden state from true readings")
    seen = {u.oriented for u in units if u.gain}
    require({i for i,v in enumerate(a.TARGETS) if v in seen} == forecast.recursive(g, len(state)),
            "forward and backward classification differ")
    # These are state probes only. The final state is not followed by another decision.
    if len(hist)>=3 and a.GAP in seen and a.RISE in seen:
        net = sum(u.score for u in units if u.gain and u.oriented in (a.GAP,a.RISE))
        probes["gap_rise_eligible"] += 1
        probes["gap_rise_disagree"] += sign(net) != sign(hist[2]-hist[1])
    if len(hist)>=3 and DOUBLE in seen:
        net = sum(u.score for u in units if u.gain and u.oriented == DOUBLE)
        probes["double_eligible"] += 1
        probes["double_disagree"] += sign(net) != sign(hist[2]-hist[1])
    if fourth and len(hist)>=4 and DELAYED in seen:
        altered = (*hist[:3], hist[2], *hist[4:])
        adjusted = a.t.reconstruct(g, len(state), altered)
        indices = [i for i,u in enumerate(units) if u.gain and u.oriented == DELAYED]
        def vote(h):
            return sign(sum(units[i].gain*sign(h[i]) for i in indices))
        probes["delayed_eligible"] += 1
        probes["delayed_changed"] += vote(adjusted) != vote(state)
        probes["delayed_disagree"] += vote(adjusted) != sign(hist[2]-hist[1])
    return seen


def measure(raw):
    summary, vectors = [], []
    for key, ref in design(raw):
        seed, phase, n = key["seed"], key["phase"], key["living"]
        path = raw/"snapshots"/f"{seed}.{phase}.z"
        body = zlib.decompress(path.read_bytes())
        require(len(body)==int(ref["bytes"]) and sha256(body).hexdigest()==ref["sha256"],
                "frame digest "+path.name)
        h = unpack_from("<19Q", body)
        require((h[13], h[15], h[17]) == (seed, int(ref["births"]), int(ref["native_mutations"]))
                and 256+h[15]-h[16]==n, "native counts")
        living = a.census(body, 57600 if phase=="source" else 72000, n)
        probes, strands, pairs = Counter(), Counter(), Counter()
        deep = 0
        views = {"wiring": Counter()}
        if phase=="fourth":
            views["D_to_C"] = Counter()
        for pair, state, _, hist in living.values():
            strands.update(pair)
            pairs[tuple(sorted(pair))] += 1
            g = expressed(pair)
            deep += cohort.deep(g, len(state))
            seen = inspect(g, state, hist, phase=="fourth", probes)
            for view, counts in views.items():
                values = seen if view=="wiring" else {replace_fourth(v) for v in seen}
                require(values == backward(g, len(state), view=="D_to_C"), "coefficient mismatch")
                counts.update(values)
                counts["any"] += bool(values.intersection(a.TARGETS))
                counts["extended"] += bool(values.intersection(EXTENDED))
        if phase=="source":
            original, entry_pairs = set(strands), set(pairs)
        key.update(distinct_pairs=len(pairs), seen_pair=sum(k for pair,k in pairs.items()
                                                          if pair in entry_pairs))
        outside = sum(k for v,k in strands.items() if v not in original)
        require(deep==key["deep"] and len(strands)==int(ref["distinct_strands"])
                and outside==int(ref["outside_source"]) and sum(strands.values())==2*n,
                "depth or strand membership")
        for view, counts in views.items():
            meta = dict(**key, view=view)
            for v in sorted(x for x in counts if isinstance(x,tuple)):
                vectors.append(dict(seed=seed, phase=phase, view=view, taps=a.encode(v), agents=counts[v]))
            summary.append(dict(**meta, **{k:counts[v] for k,v in NAMED.items()},
                                any_of_three=counts["any"], any_or_double=counts["extended"],
                                **{k:probes[k] if view=="wiring" else "" for k in PROBES}))
    return {"census.csv":encoded(summary), "vectors.csv":encoded(vectors)}


def check_tables():
    """Check all observable margins. The individual overlaps require the raw frames."""
    outputs = {}
    for r in read(HERE/"vectors.csv"):
        key = (int(r["seed"]),r["phase"],r["view"])
        v = a.trim(tuple(map(int,r["taps"].split())))
        counts = outputs.setdefault(key, Counter())
        require(len(v)<=6 and r["taps"]==a.encode(v) and v not in counts, "vector key")
        counts[v] = int(r["agents"])
    rows = []
    summary = iter(read(HERE/"census.csv"))
    for ref, _ in design(None):
        seed, phase, n = ref["seed"], ref["phase"], ref["living"]
        for view in (["wiring","D_to_C"] if phase=="fourth" else ["wiring"]):
            raw = next(summary)
            r = {k: int(v) if v.isnumeric() else v for k,v in raw.items()}
            rows.append(r)
            require(all(r[k]==v for k,v in ref.items()) and r["view"]==view, "frame order")
            counts = outputs.pop((seed,phase,view),Counter())
            require(all(0<x<=n for x in counts.values()) and sum(counts.values())<=6*n
                    and all(counts[v]==r[k] for k,v in NAMED.items()), "vector coverage")
            total, extended = r["any_of_three"], r["any_or_double"]
            require(max(counts[v] for v in a.TARGETS)<=total<=sum(counts[v] for v in a.TARGETS)
                    and max(total,counts[DOUBLE])<=extended<=min(total+counts[DOUBLE],r["deep"],n),
                    "union counts")
            require(1<=r["distinct_pairs"]<=n and 0<=r["seen_pair"]<=n
                    and (phase!="source" or r["seen_pair"]==n), "memory pairs")
            if view=="wiring":
                original = counts
                pairs = (r["distinct_pairs"],r["seen_pair"])
                require(0<=r["gap_rise_disagree"]<=r["gap_rise_eligible"]<=min(r["gap"],r["rise"])
                        and 0<=r["double_disagree"]<=r["double_eligible"]<=r["double_older"]
                        and 0<=r["delayed_disagree"]<=r["delayed_eligible"]<=r["delayed"]*(phase=="fourth")
                        and 0<=r["delayed_changed"]<=r["delayed_eligible"], "sign comparisons")
            else:
                require(pairs==(r["distinct_pairs"],r["seen_pair"]) and all(r[k]=="" for k in PROBES)
                        and set(counts)==set(map(replace_fourth,original)),
                        "substitution vectors")
                for v,k in counts.items():
                    contributing = [x for w,x in original.items() if replace_fourth(w)==v]
                    require(max(contributing)<=k<=sum(contributing), "substitution coverage")
    require(next(summary,None) is None and not outputs, "extra frame")
    return rows


def summarize(rows):
    def group(phase, view="wiring"):
        return [r for r in rows if r["phase"]==phase and r["view"]==view]

    def count(label, data):
        print(label, len(data), "populations. Universal older, curve, gap, union, extended",
              *(sum(r[k]==r["living"] for r in data)
                for k in ("older","curve","gap","any_of_three","any_or_double")))
        print("  Agents, exact union, extended, unseen pair",
              *(sum(r[k] for r in data) for k in ("living","any_of_three","any_or_double")),
              sum(r["living"]-r["seen_pair"] for r in data))

    entry = group("source")
    count("Entry",entry)
    print("  With any carrier", sum(bool(r["any_of_three"]) for r in entry))
    flagged = {r["seed"] for r in entry if 3*r["any_of_three"]>=r["living"]}
    for phase in ("hard","frozen","fourth"):
        cohort_rows = group(phase)
        count(phase,cohort_rows)
        survived = {r["seed"] for r in cohort_rows}
        print("  One-third flag hits",len(flagged & survived),"missed",sorted(survived - flagged),
              "false alarms",sorted(flagged - survived))
    count("Fourth after formal substitution",group("fourth","D_to_C"))
    ordinary = {r["seed"] for r in group("hard")}
    count("Frozen on ordinary successes",[r for r in group("frozen") if r["seed"] in ordinary])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path,help="complete run.py output including snapshots")
    args = cli.parse_args()
    if args.raw:
        for name, blob in measure(args.raw).items():
            require((HERE/name).read_bytes()==blob, "raw census differs in "+name)
        print("Raw panel and controls matched. Regenerated both tables from all native frames.")
    else:
        print("Published tables only. Supply --raw to recompute individual counts and overlaps.")
    summarize(check_tables())
