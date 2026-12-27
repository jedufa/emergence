"""Rebuild all paired tests, forecast errors and reporting records for 1,024 origins."""
import argparse
from bisect import bisect_left, bisect_right
import csv
from fractions import Fraction
from hashlib import sha256
import io
import json
from math import comb
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.opening import follow, long_analysis, run as opening
from examples.research.duet.experience.opening.gradual import audit
from examples.research.duet.experience.origin_link import forecast, validation
from examples.research.duet.experience.origin_link.independent import census, run
from examples.research.duet.experience.upkeep.analyze import display, exact, require

HEADER = follow.HEADER
CARRY = ("prefix", *opening.DIAG[:12], "duration", "first_grand", "grand", "two",
         "seed", "arm", "first_unit", "first_deep")
FLAGS = ("pattern_flag","response_flag")
REFERENCE = ("origins.csv","prediction.csv","ranks.csv","tests.csv")


def render(rows, fields=None):
    if fields is None:
        fields = list(rows[0])
    return audit.encode(fields,([display(r[k]) for k in fields] for r in rows))


def restore(reader):
    """Inactive rows preserve the last clock and cumulative observations on their own path."""
    records, rows = {}, []
    for phase, part in follow.SPEC:
        prev = records.get((phase,part-1)) if part>1 or phase=="source" else records["source",24]
        if prev is None or int(prev["active"]):
            raw = next(reader,None)
            require(raw is not None and len(raw)==len(HEADER),"missing live record")
            v = dict(zip(HEADER,raw))
            require(int(v["ticks"])>0,"inactive row in entered records")
        else:
            v = dict.fromkeys(HEADER,"0")
            v.update({k:prev[k] for k in CARRY})
            v.update(start=str(int(prev["start"])+int(prev["ticks"])), phase=phase, part=str(part))
        records[phase,part] = v
        rows.append(list(v.values()))
    return rows


def check_response(t,v):
    # Recompute the flag from counts, with integer arithmetic even at equality.
    last = [t["source",i] for i in (22,23,24)]
    n = sum(q["probes"] for q in last)
    net = sum(q["favors"]-q["avoids"] for q in last)
    ratio = Fraction(net,n) if n else Fraction(0)
    require(v["response"]==ratio and v["probe_count"]==n and
            v["flag"]==int(bool(v["alive57600"]) and bool(n) and 4*net>=n),"signed-response drift")


def survival(rows, other):
    outcomes = [(bool(v["alive72000"]),bool(v[other])) for v in rows]
    both = outcomes.count((True,True))
    neither = outcomes.count((False,False))
    q = exact([int(a)-int(b) for a,b in outcomes])
    q["adjusted"] = min(1,4*q["p"])
    win, loss = outcomes.count((True,False)), outcomes.count((False,True))
    # Enumerate both tails as the binomial mass at least as far from zero.
    n = win+loss
    tail = sum(comb(n,k) for k in range(n+1) if abs(n-2*k)>=abs(win-loss))
    require((win,loss,both+neither)==(q["wins"],q["losses"],q["ties"])
            and q["p"]==float(Fraction(tail,2**n)),"exact sign test")
    return dict(restriction=other,both=both,neither=neither,**q)


def prediction(rows, feature):
    q = validation.table(rows,feature)
    # Condition on fixed survivor count and sample flagged entrants instead.
    successes, marked = q["hit"]+q["miss"], q["hit"]+q["false"]
    n = q["entrants"]
    weight = sum(comb(successes,k)*comb(n-successes,marked-k)
                 for k in range(q["hit"],min(successes,marked)+1))
    require(q["p"]==float(Fraction(weight,comb(n,marked))) and
            q["adjusted"]==min(1,4*q["p"]),"exact Fisher check")
    return q


def ranking(rows,feature):
    # Locate survivors among sorted failed entrants, with equal values forming ties.
    positive = [v[feature] for v in rows if v["alive72000"]]
    negative = sorted(v[feature] for v in rows if v["alive57600"] and not v["alive72000"])
    pairs = len(positive)*len(negative)
    wins = sum(bisect_left(negative,x) for x in positive)
    losses = sum(len(negative)-bisect_right(negative,x) for x in positive)
    ties = pairs-wins-losses
    accuracy = Fraction(2*wins+ties,2*pairs) if pairs else None
    result = dict(feature=feature,pairs=pairs,wins=wins,losses=losses,ties=ties,accuracy=accuracy)
    require(forecast.rankings(rows,feature)==result,"orderings disagree")
    return result


def flag_errors(rows):
    for v in rows:
        if not v["alive57600"]:
            continue
        for flag in FLAGS:
            if bool(v[flag])!=bool(v["alive72000"]):
                yield dict(seed=v["seed"],feature=flag,error="false_alarm" if v[flag] else "miss",
                           entered=v["alive57600"],carriers=v["carriers"],prevalence=v["prevalence"],
                           response=v["response"],end=v["alive72000"])


def analysis(data, graphs, digests, seeds=run.SEEDS, controls=run.CONTROL):
    frames = census.parse(graphs,digests)
    results, branches, full, replay = [], [], [], []
    reader = csv.reader(io.StringIO(data.decode(),newline=""))
    require(next(reader,None)==HEADER,"wrong window header")
    for seed in seeds:
        rows = restore(reader)
        t = long_analysis.validate(seed,validation.ARM,rows)
        v = long_analysis.summary(seed,validation.ARM,rows[0][0],t)
        check_response(t,v)
        branches.extend(long_analysis.restrictions(seed,validation.ARM,t))
        for label, slot in validation.LABELS.items():
            facts = census.prediction(t[slot],frames.pop((seed,label),None))
            v.update({("" if label=="source" else "end_")+k:x for k,x in facts.items()})
        v["response_flag"] = v["flag"]
        results.append(v)
        full.extend(rows)
        if seed in controls:
            replay.extend(rows)
    require(next(reader,None) is None and not frames,"unexpected observations or graphs")
    raw = {"panel.csv":audit.encode(HEADER,full),"control.csv":audit.encode(HEADER,replay)}
    counts = dict(origins=len(results), at2400=sum(v["alive2400"]>0 for v in results),
                  at4800=sum(v["alive4800"]>0 for v in results),
                  entrants=sum(v["alive57600"]>0 for v in results),
                  survived=sum(v["alive72000"]>0 for v in results),
                  short=sum(v["short"]>0 for v in results),third=sum(v["third"]>0 for v in results),
                  **{k:sum(v[k] for v in results) for k in ("births","ticks","decisions","paid")})
    outputs = {"origins.csv":render(results), "branches.csv":render(branches),
               "prediction.csv":render([prediction(results,k) for k in FLAGS]),
               "ranks.csv":render([ranking(results,k) for k in ("prevalence","response")]),
               "tests.csv":render([survival(results,k) for k in ("short","third")]),
               "errors.csv":render(flag_errors(results),("seed","feature","error","entered","carriers",
                                                        "prevalence","response","end")),
               "states.csv":digests}
    receipt = {k:dict(bytes=len(blob), rows=blob.count(b"\n")-1, sha256=sha256(blob).hexdigest())
               for k,blob in {**raw, "states.csv":digests,"graphs.csv":graphs}.items()}
    outputs["records.json"] = (json.dumps(dict(intact=counts,files=receipt),indent=2)+"\n").encode()
    outputs.update(audit.split(data))
    outputs.update({name.replace("entered_","graphs_"):blob for name,blob in audit.split(graphs)})
    return raw,outputs


def graph_table(folder):
    columns = audit.encode(census.COLUMNS,[])
    records = [columns]
    for path in sorted(folder.glob("graphs_*.csv")):
        raw = path.read_bytes()
        require(raw.startswith(columns),"graph header")
        records.append(raw[len(columns):])
    return b"".join(records)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path,help="compare native frames, full windows and the unchanged analysis")
    cli.add_argument("--write",type=Path,help="write new evidence from --raw")
    cli.add_argument("--evidence",type=Path,default=HERE/"data")
    args = cli.parse_args()
    if args.write and not args.raw:
        cli.error("--write requires --raw")
    if args.raw:
        data = audit.compact(args.raw,HEADER)
        graphs,digests = census.harvest(args.raw/"snapshots",run.SEEDS)
    else:
        data = audit.join(args.evidence,HEADER)
        graphs = graph_table(args.evidence)
        digests = (args.evidence/"states.csv").read_bytes()
    raw,outputs = analysis(data,graphs,digests)
    if args.raw:
        for name, blob in raw.items():
            require((args.raw/name).read_bytes()==blob,"different observations or controls "+name)
        for name in REFERENCE:
            require((args.raw/"reference"/name).read_bytes()==outputs[name],"different original analysis "+name)
    if args.write:
        args.write.mkdir(parents=True)
        for name,blob in outputs.items():
            (args.write/name).write_bytes(blob)
    else:
        for prefix in ("entered_","graphs_"):
            require({p.name for p in args.evidence.glob(prefix+"*.csv")} ==
                    {n for n in outputs if n.startswith(prefix)}, "wrong set of tables")
        for name,blob in outputs.items():
            require((args.evidence/name).read_bytes()==blob, "different summary or observation "+name)
    print("Verified 1,024 starts, both paired comparisons, two flag tests, rankings and all errors.")
    if args.raw:
        print("Native frames, all windows, 16 controls and all original forecast tables matched.")


if __name__=="__main__":
    main()
