"""Audit stationary wide neighborhoods and compare actual and same-state admissions."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.opening import local, long_analysis
from examples.research.duet.experience.opening.gradual import audit, radius
from examples.research.duet.experience.upkeep.analyze import exact, require

HEADER, config = radius.HEADER, radius.config
CELLS = radius.FIELDS[:4]


def check_local(v, first, level):
    require(level==8, "wrong local radius condition")
    if v is first:
        local.short.check_funnel(dict(v,with_gather=v["first_allowed"]), level)
        require(not v["with_gather"] or 0 < v["adjacent"] <= v["with_gather"] <= (v["first_birth"] or 512),
                "founder gathering")
        require(not v["first_allowed"] or 0 < v["with_gather"] <= v["first_allowed"], "first admission")
    require(v["first_allowed"]==first["first_allowed"], "changed admission")
    ready = [v[k] for k in local.READY]
    paid = [v[k] for k in local.PAID]
    require(sum(ready) <= v["gathers"] and not paid[0] and sum(paid)==v["gather_parents"]
            and all(a<=b for a,b in zip(paid,ready)), "impossible occupancy")
    high = v["max_parent_density"]
    require(high<=8 and bool(high)==bool(sum(paid))
            and all(i<=high or not n for i,n in enumerate(paid)), "parent density")
    require(v["mixed"]+v["gathering"] <= v["mutual_gather"] <= v["admitted"] <= v["potential"]
            <= sum(i*n for i,n in enumerate(ready)), "potential")
    require(v["resting"] <= v["rest_mutual"] <= v["rest_pairs"] <= 2*v["decisions"], "rest admission")
    require(sum(v[k] for k in CELLS)==v["potential"] and v["both"]+v["w_only"]==v["admitted"]
            and v["both"]+v["l_only"] <= ready[1]+2*ready[2], "shadow cross-tabulation")


def describe(seed, name, t):
    for _ in long_analysis.restrictions(seed, name, t):
        pass
    x, y, z = [t["source",i] for i in (1,2,24)]
    intact = [v for (p,i),v in t.items() if p in ("source","hard")]
    return dict(seed=seed, name=name, first_birth=x["first_birth"], at2400=x["active"],
                rest_second=y["resting"], at4800=y["active"],
                established=int(bool(y["active"] and y["resting"])), entered=z["active"], deep=z["deep"],
                end=t["hard",4]["active"], short=t["short",4]["active"], third=t["third",4]["active"],
                high=max(v["max_parent_density"] for v in intact),
                **{k:sum(v[k] for v in intact) for k in ("births","ticks","decisions","paid","empty_payers")})


def read(data, seeds):
    records, cases, first_rows, all_rows = {}, {}, [], []
    with io.StringIO(data.decode(), newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader)==HEADER, "wrong radius windows")
        for seed, name, rows in audit.restore(reader, seeds, HEADER, radius.ARMS):
            t = long_analysis.validate(seed, name, rows, study=sys.modules[__name__])
            cases[seed,name] = describe(seed,name,t)
            records[seed,name] = t
            if seed==seeds[0]:
                first_rows.extend(rows)
            all_rows.extend(rows)
    for seed in seeds:
        require(cases[seed,"PW"]["first_birth"]==cases[seed,"SW"]["first_birth"], "first birth")
    return cases, records, {"panel.csv":audit.encode(HEADER,all_rows),"alt.csv":audit.encode(HEADER,first_rows)}


def measures(rows):
    def total(k):
        return sum(v[k] for v in rows)
    return dict(potential=total("potential"), admitted=total("admitted"),
                **{k:total(k) for k in CELLS}, births=total("births"),
                gather_births=total("mixed")+total("gathering"),
                gather_parents=total("gather_parents"), decisions=total("decisions"))


def windows(records):
    for name in radius.ARMS:
        worlds = [t for (s,n),t in records.items() if n==name]
        for group in ("all", "entrants"):
            sample = [t for t in worlds if group=="all" or t["source",24]["active"]]
            for label, phase, parts in (("early","source",[1]), ("later","source",range(2,25)),
                                        ("mature","source",[24]), ("risk","hard",range(1,5))):
                rows = [measures([t[phase,j] for j in parts]) for t in sample]
                yield dict(name=name, group=group, period=label, n=len(rows),
                           alive_at_start=sum(v["decisions"]>0 for v in rows),
                           with_parent=sum(v["gather_parents"]>0 for v in rows), **measures_sum(rows))


def measures_sum(rows):
    return {k:sum(v[k] for v in rows) for k in measures([])}


def compare(a, b, numerator, denominator):
    if not a[denominator] or not b[denominator]:
        return "undefined"
    d = b[numerator]*a[denominator] - a[numerator]*b[denominator]
    return "down" if d<0 else "up" if d>0 else "same"


def changes(records, rebound=False):
    for (seed,name),t in records.items():
        if not t["source",24]["active"]:
            continue
        if rebound:  # Exploratory, after seeing the aggregate challenge rates.
            a = measures([t["source",24]])
            b = measures([t["hard",j] for j in range(1,5)])
        else:
            a, b = [measures([t["source",j]]) for j in (1,24)]
        first, last = ("mature_","risk_") if rebound else ("early_","mature_")
        yield dict(seed=seed, name=name, admission=compare(a,b,"admitted","potential"),
                   gathering=compare(a,b,"gather_births","births"),
                   **{first+k:v for k,v in a.items()}, **{last+k:v for k,v in b.items()})


def paired(cases, seeds):
    for name in radius.ARMS:
        for code in "LT":
            rival = name[0]+code
            for metric in ("established", "end"):
                def yes(s,n):
                    return int(cases[s,n][metric]>0)
                stats = exact([yes(s,name)-yes(s,rival) for s in seeds])
                yield dict(first=name, second=rival, endpoint=metric,
                           **{key:stats[key] for key in ("wins","losses","ties","p")},
                           adjusted=min(1,8*stats["p"]))


def totals(cases):
    for name in radius.ARMS:
        group = [v for (s,n),v in cases.items() if n==name]
        yield dict(name=name, n=len(group),
                   **{k:sum(v[k]>0 for v in group) for k in ("first_birth","at2400","rest_second",
                                                             "at4800","established","entered","deep",
                                                             "end","short","third")},
                   **{k:sum(v[k] for v in group) for k in ("births","ticks","decisions","paid","empty_payers")})


def analyze(data, repeat):
    cases, records, raw = read(data, radius.SEEDS)
    # Bind the reused comparisons to the repeat. Reconstruct the controls independently.
    _, baseline = audit.audit(audit.join(repeat), radius.SEEDS)
    for name, blob in baseline.items():
        require((repeat/name).read_bytes()==blob, "repeat mismatch "+name)
    outputs = {"origins.csv":audit.table(list(cases.values())), "totals.csv":audit.table(list(totals(cases))),
               "eligibility.csv":audit.table(list(windows(records)))}
    fields = ["seed","name","admission","gathering",*[p+k for p in ("early_","mature_") for k in measures([])]]
    outputs["changes.csv"] = audit.encode(fields,(row.values() for row in changes(records)))
    fields = fields[:4]+[p+k for p in ("mature_","risk_") for k in measures([])]
    outputs["rebound.csv"] = audit.encode(fields,(row.values() for row in changes(records, True)))
    for v in csv.DictReader(io.StringIO(baseline["origins.csv"].decode())):
        cases[int(v["seed"]),v["name"]] = {k:int(v[k]) for k in ("established","end")}
    outputs["paired.csv"] = audit.table(list(paired(cases, radius.SEEDS)))
    receipt = {k:dict(bytes=len(blob), rows=blob.count(b"\n")-1, sha256=sha256(blob).hexdigest())
               for k,blob in raw.items()}
    receipt["repeat_origins_sha256"] = sha256(baseline["origins.csv"]).hexdigest()
    outputs["records.json"] = (json.dumps(receipt,indent=2)+"\n").encode()
    outputs.update(audit.split(data))
    return raw,outputs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--write", type=Path, help="make new evidence directory from --raw")
    cli.add_argument("--evidence", type=Path, default=HERE/"wide")
    cli.add_argument("--repeat", type=Path, default=HERE/"repeat")
    args = cli.parse_args()
    if args.write and not args.raw:
        cli.error("--write requires --raw")
    data = audit.compact(args.raw, HEADER) if args.raw else audit.join(args.evidence, HEADER)
    raw,outputs = analyze(data, args.repeat)
    if args.raw:
        for name, blob in raw.items():
            require((args.raw/name).read_bytes()==blob, "mismatched raw control or inactive history "+name)
    if args.write:
        args.write.mkdir(parents=True)
        for name, blob in outputs.items():
            (args.write/name).write_bytes(blob)
    else:
        require({p.name for p in args.evidence.glob("entered_*.csv")} ==
                {n for n in outputs if n.startswith("entered_")}, "wrong set of entered-window files")
        for name, blob in outputs.items():
            require((args.evidence/name).read_bytes()==blob, "mismatched evidence "+name)
    print("Verified 48 matched origins, both wide laws and the earlier repeat tables.")
    if args.raw:
        print("All raw wide-rule records and the control build matched.")


if __name__=="__main__":
    main()
