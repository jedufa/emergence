"""Recompute the three case tables and enforce the native controls on both builds."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.duplication.delay.matched.balance import study

check, a = study.check, study.a
DATA = HERE/"data"
EMPTY = sha256(b"").hexdigest()
OUTCOME = (*a.MEASURES,"state_sha256","memory_sha256")
OLD = {(0,"intact"):"normal", (0,"fourth"):"cut", (0,"flat"):"flat",
       (1,"intact"):"novel", (1,"flat"):"novelflat"}


def validate(r, parent, intact):
    n,t,d,b,p,e,s,altered = (r[k] for k in a.MEASURES)
    check(all(type(r[k])==int and r[k]>=0 for k in a.MEASURES), "negative or invalid counter")
    check(0<t<=14400 and t<=d<=512*t and n<=512 and (not n or t==14400), "invalid horizon")
    check(n<=parent["active"]+b and d>=parent["active"]+t-1, "impossible population accounting")
    check(b<=d and p<=min(d,e+s) and e<=6*d and s<=9*e and altered<=d, "invalid charges or votes")
    for k in ("state_sha256","memory_sha256"):
        check(re.fullmatch(r"[a-f0-9]{64}",r[k]), "invalid digest")
    check((r["memory_sha256"]==EMPTY)==(n==0) and r["state_sha256"]!=EMPTY, "empty state or memory")
    if r["risk"]==384 and not r["pooled"]:
        original = OLD.get((int(r["field"]!=r["seed"]),r["score"]))
        if original:
            check(all(r[k]==parent[original+"_"+k] for k in a.MEASURES)
                  and r["state_sha256"]==parent[original+"_sha256"], "parent challenge drift")
    if r["score"]=="intact" or (parent["arm"]=="sham" and r["score"]=="flat"):
        check(not altered, "unexpected score change")
    if not altered:
        check(all(r[k]==intact[k] for k in OUTCOME), "unchanged scores with divergent replay")


def read(path, parents):
    rows = []
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        check(tuple(reader.fieldnames or ())==study.HEADER, "invalid header")
        for p in parents:
            for risk in (384,144):
                for pool in (0,1):
                    for field in (p["seed"], p["field"]):
                        for score in ("intact","fourth","flat"):
                            r = next(reader,None)
                            check(r and None not in r and None not in r.values(), "incomplete entry")
                            for k in (*study.HEADER[:4],*a.MEASURES):
                                r[k] = int(r[k])
                            check(tuple(r[k] for k in study.HEADER[:5])==(p["seed"],field,risk,pool,score),
                                  "assignment order or coverage drift")
                            if score=="intact":
                                intact = r
                            validate(r,p,intact)
                            rows.append(r)
        check(next(reader,None) is None, "additional branches")
    check(path.read_bytes()==study.table(rows,study.HEADER), "noncanonical table")
    return rows


def summarize(rows, parents):
    cases = []
    for p in parents:
        endpoints = {}
        for risk in (384,144):
            for pool in (0,1):
                name = str(risk)+("_pooled" if pool else "_individual")
                subset = [r for r in rows if r["seed"]==p["seed"] and r["risk"]==risk and r["pooled"]==pool]
                endpoints[name] = {score:[[r["active"],r["ticks"]] for r in subset if r["score"]==score]
                                   for score in study.SCORES}
        cases.append(dict(seed=p["seed"], field=p["field"], arm=p["arm"], outcomes=endpoints))
    return cases


def verify(folder=DATA, record=False):
    folder = Path(folder)
    check(not record or not folder.resolve().is_relative_to(study.base.ROOT), "only record a private replay")
    paths = ("identity.json","main.csv","alt.csv")
    digests = {name:study.base.digest(folder/name) for name in paths}
    identity = study.identity()
    check((folder/"identity.json").read_bytes()==study.encoded(identity), "inputs changed")
    parents = study.parents()
    rows = read(folder/"main.csv",parents)
    check((folder/"alt.csv").read_bytes()==study.table(rows,study.HEADER), "alternate disagreement")
    check(all(study.base.digest(folder/name)==h for name,h in digests.items()), "evidence changed")
    result = dict(registration=identity["registration"],sha256=digests,branches=len(rows),
                  cases=summarize(rows,parents),schema="duet.delay.balance.v1",
                  scope="Selected histories only. Each pair is [final population, challenge ticks], "
                        "original field then alternate field. All branches freeze mutations.")
    path = folder/"summary.json"
    if record:
        study.native.save(path,study.encoded(result))
    check(path.read_bytes()==study.encoded(result), "summary drift")
    return result


def cells_check(folder):
    """For private runs only, reconstruct final hidden cells from live observations."""
    from examples.research.duet.experience.duplication.delay.matched.readings import cells
    verify(folder)
    parents = study.parents()
    rows = read(folder/"main.csv",parents)
    answer = {}
    for mode in study.base.MODES:
        counts = dict(snapshots=0,agents=0,cells=0)
        for parent in parents:
            path = folder/("work-"+mode)/str(parent["seed"])
            selected = [r for r in rows if r["seed"]==parent["seed"]]
            native = [selected[study.GRID.index(p)] for p in study.BRANCHES]
            result = cells.case(path,parent,native)
            for k in counts:
                counts[k] += result[k]
        answer[mode] = counts
    check(answer["main"]==answer["alt"], "discrepant cell counts")
    return answer


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", nargs="?", type=Path, default=DATA)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--cells", action="store_true", help="check raw snapshots in a private replay")
    args = cli.parse_args()
    result = cells_check(args.folder) if args.cells else verify(args.folder,args.record)
    print(json.dumps(result,sort_keys=True,separators=(",",":")))
