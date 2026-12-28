"""Recompute paired survival changes with no pooling across the two studies."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[7]))
from examples.research.duet.experience.duplication.delay.matched.readings import run

DATA = HERE/"data"
a, check = run.a, run.check
EMPTY = sha256(b"").hexdigest()
LEGACY = {(0,0,0):"normal", (0,0,3):"cut", (0,1,0):"flat", (1,0,0):"novel", (1,1,0):"novelflat"}
POSITIONS = (0, 2, 3, 4)
ENDS = ("original", "alternate", "both")
VALUES = (*a.MEASURES, "state_sha256", "memory_sha256")


def validate(row, parent, probe, intact):
    alt, flat, position = probe
    n,t,d,b,p,e,s,altered = (row[k] for k in a.MEASURES)
    check(all(type(row[k])==int and row[k]>=0 for k in a.MEASURES), "negative or invalid counter")
    check(0<t<=14400 and t<=d<=512*t and n<=512 and (not n or t==14400), "branch horizon")
    # The first decision round includes every entrant. Each further
    # executed tick needs at least one survivor. Only births add agents.
    check(n<=parent["active"]+b and d>=parent["active"]+t-1, "branch population")
    check(b<=d and p<=min(d,e+s) and e<=6*d and s<=9*e and altered<=d, "branch costs or scores")
    for name in ("state_sha256", "memory_sha256"):
        check(re.fullmatch(r"[a-f0-9]{64}", row[name]), "invalid digest")
    check((row["memory_sha256"]==EMPTY)==(n==0) and row["state_sha256"]!=EMPTY, "empty state or memory")
    if probe in LEGACY:
        prefix = LEGACY[probe]+"_"
        check(all(row[k]==parent[prefix+k] for k in a.MEASURES)
              and row["state_sha256"]==parent[prefix+"sha256"], "parent challenge drift")
    if not (flat or position):
        check(not altered, "unexpected intervention")
    elif not altered:
        check(all(row[k]==intact[k] for k in VALUES), "unchanged scores with divergent replay")


def read(path, parents):
    rows = []
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        check(tuple(reader.fieldnames or ())==run.HEADER, "branch header")
        for parent in parents:
            seed = parent["seed"]
            source = "earlier" if seed==run.EARLIER else "matched"
            for alt, field in enumerate((seed,parent["field"])):
                intact = None
                for flat in (0,1):
                    for position in POSITIONS:
                        r = next(reader, None)
                        check(r and None not in r and None not in r.values(), "incomplete branch")
                        for k in ("seed", "field", "flat", "replace", *a.MEASURES):
                            r[k] = int(r[k])
                        check(tuple(r[k] for k in run.HEADER[:5])==(source,seed,field,flat,position),
                              "assignment or order drift")
                        if not (flat or position):
                            intact = r
                        validate(r, parent, (alt,flat,position), intact)
                        rows.append(r)
        check(next(reader, None) is None, "additional branch")
    check(path.read_bytes()==run.table(rows), "noncanonical table")
    return rows


def pair(rows):
    states = {(r["seed"],r["flat"],r["replace"],int(r["field"]!=r["seed"])):int(r["active"]>0) for r in rows}

    def status(seed, flat, cut):
        left, right = (states[seed,flat,cut,j] for j in (0,1))
        return left, right, left*right

    pairs = []
    for r in rows:
        seed, flat, cut = r["seed"], r["flat"], r["replace"]
        if seed!=r["field"]:
            continue
        row = dict(source=r["source"], seed=seed, focal=int(seed in run.FOCAL), flat=flat, replace=cut)
        for k, was, now in zip(ENDS, status(seed,flat,0), status(seed,flat,cut), strict=True):
            row[k] = now
            row[k+"_lost"] = int(was>now)
            row[k+"_rescued"] = int(was<now)
        pairs.append(row)
    return pairs


def summarize(pairs):
    result = {}
    for flat in (0,1):
        for cut in POSITIONS:
            selected = [r for r in pairs if r["flat"]==flat and r["replace"]==cut]
            name = ("flat" if flat else "usual")+"_"+str(cut)
            result[name] = {k:{label:sum(r[k+suffix] for r in selected)
                               for label,suffix in (("survived",""),("lost","_lost"),("rescued","_rescued"))}
                            for k in ENDS}
    return dict(cases=len(pairs)//8, outcomes=result)


def verify(folder=DATA, record=False):
    folder = Path(folder)
    check(not record or not folder.resolve().is_relative_to(run.study.ROOT), "record only outside the checkout")
    names = ("identity.json", "source-main.csv", "source-alt.csv", "main.csv", "alt.csv")
    digests = {name:run.study.digest(folder/name) for name in names}
    identity = run.identity()
    check((folder/"identity.json").read_bytes()==run.encoded(identity), "input identity drift")
    parents = run.cases()
    for mode in run.study.MODES:
        check((folder/("source-"+mode+".csv")).read_bytes()==run.table(parents, a.HEADER), "source row drift")
    rows = read(folder/"main.csv", parents)
    check((folder/"alt.csv").read_bytes()==run.table(rows), "alternate disagreement")
    pairs = pair(rows)
    cases = run.table(pairs, tuple(pairs[0]))
    check(all(run.study.digest(folder/name)==h for name,h in digests.items()), "input changed during audit")
    summary = dict(schema="duet.delay.readings.v1", registration=identity["registration"],
                   matched=summarize([r for r in pairs if r["source"]=="matched"]),
                   focal=summarize([r for r in pairs if r["focal"]]),
                   earlier=summarize([r for r in pairs if r["source"]=="earlier"]),
                   sha256={**digests, "pairs.csv":sha256(cases).hexdigest()},
                   scope="Exploratory, within existing histories. Focal cases are a matched subset. "
                         "Compare each substitution to no substitution at the same timing and field. "
                         "Both denotes survival on both fields. The earlier case stays separate.")
    for name, blob in (("pairs.csv",cases), ("summary.json",run.encoded(summary))):
        path = folder/name
        if record:
            run.native.save(path, blob)
        check(path.read_bytes()==blob, "derived evidence drift in "+name)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", nargs="?", type=Path, default=DATA)
    cli.add_argument("--record", action="store_true", help="create missing derived files in a private replay")
    args = cli.parse_args()
    if args.record and args.folder.resolve().is_relative_to(run.study.ROOT):
        cli.error("record only outside the checkout")
    print(json.dumps(verify(args.folder, args.record), sort_keys=True, separators=(",", ":")))
