"""Rehydrate all windows, audit the controls and recompute paired outcomes."""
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
from examples.research.duet.experience.opening import follow, local, long_analysis, run
from examples.research.duet.experience.opening.gradual import panel
from examples.research.duet.experience.upkeep.analyze import exact, require

HEADER = panel.HEADER
config = panel.config
CARRY = ("prefix", *run.DIAG[:12], "first_allowed", "K", "first_grand",
         "grand", "two", "seed", "arm", "first_unit", "first_deep")


def encode(head, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(head)
    writer.writerows(rows)
    return stream.getvalue().encode()


def table(rows):
    return encode(rows[0], (row.values() for row in rows))


def check_local(v, first, level):
    stages = [v[k] for k in panel.STAGES]
    require(sum(stages) == v["gather_parents"] and
            (not stages[-1] if v is first else not any(stages[:4])), "wrong time of gathering parent")
    if level in (0, 2):
        local.check_local(v, first, level)
        return
    require(level in (4, 5), "unknown schedule")
    # Both timed rules allow all gatherers until after founder death.
    if v is first:
        local.short.check_funnel(v, 2400)
        require(v["first_allowed"] == v["with_gather"], "premature restriction")
        require(level == 5 or v["admitted"] == v["potential"], "early abrupt closure")
    else:
        require(not v["admitted"] and not v["gather_parents"], "gathering after closure")
    require(v["first_allowed"] == first["first_allowed"], "first admission changed")
    ready = [v[key] for key in local.READY]
    paid = [v[key] for key in local.PAID]
    require(sum(ready) <= v["gathers"] and not paid[0] and sum(paid) == sum(stages)
            and all(a <= b for a,b in zip(paid,ready)), "impossible occupancy")
    if level == 5:
        for i in range(1,5):
            require(sum(paid[i:]) <= sum(stages[:5-i]), "too many high-degree parents")
    require(v["mixed"] + v["gathering"] <= v["mutual_gather"] <= v["admitted"] <= v["potential"]
            <= sum(i*n for i,n in enumerate(ready)), "gather admission")
    require(v["resting"] <= v["rest_mutual"] <= v["rest_pairs"] <= 2*v["decisions"],
            "rest admission")


def restore(reader, seeds, header=HEADER, arms=panel.ARMS):
    """Omit only records with no elapsed time. The frozen clock follows its parent branch."""
    for seed in seeds:
        for name in arms:
            records = {}
            rows = []
            for phase, part in follow.SPEC:
                parent = records.get((phase, part-1)) if part>1 or phase=="source" else records["source",24]
                if parent is None or int(parent["active"]):
                    row = next(reader, None)
                    require(row is not None and len(row)==len(header), "missing live window")
                    v = dict(zip(header, row))
                    require(int(v["ticks"])>0, "inactive record in entered windows")
                else:
                    v = dict.fromkeys(header, "0")
                    v.update({k:parent[k] for k in CARRY})
                    v.update(start=str(int(parent["start"])+int(parent["ticks"])), phase=phase, part=str(part))
                rows.append(list(v.values()))
                records[phase,part] = v
            yield seed, name, rows
    require(next(reader, None) is None, "trailing live record")


def compact(raw, header=HEADER):
    with (raw/"panel.csv").open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader) == header, "panel header")
        return encode(header, (row for row in reader if int(row[header.index("ticks")])))


def split(data):
    """Keep the text tables small enough to read one file at a time."""
    header, *rows = data.splitlines(keepends=True)
    part, chunk = 1, [header]
    size = len(header)
    for row in rows:
        if size + len(row) > 400000:
            yield f"entered_{part:02}.csv", b"".join(chunk)
            part, chunk, size = part+1, [header], len(header)
        chunk.append(row)
        size += len(row)
    yield f"entered_{part:02}.csv", b"".join(chunk)


def join(evidence, columns=HEADER):
    header = encode(columns, [])
    data = [header]
    for path in sorted(evidence.glob("entered_*.csv")):
        part = path.read_bytes()
        require(part.startswith(header), "unexpected entered-window header")
        data.append(part[len(header):])
    require(len(data)>1, "no entered windows")
    return b"".join(data)


def replay_controls(first):
    alt, clock = [], []
    for name in panel.ARMS:
        rows = first[name]
        alt.extend(rows)
        if name[1] in "RA":
            for row in rows:
                v = dict(zip(HEADER, row))
                v["duration"] = "0" if name[1]=="R" else "2400"
                clock.append([v[k] for k in follow.HEADER])
    return {"alt.csv": encode(HEADER, alt), "clock.csv": encode(follow.HEADER, clock)}


def describe(seed, name, prefix, t):
    for _ in long_analysis.restrictions(seed, name, t):
        pass
    x, y, z, end = [t[k] for k in (("source",1), ("source",2), ("source",24), ("hard",4))]
    intact = [v for (p,i),v in t.items() if p in ("source","hard")]
    def total(k, vs=intact):
        return sum(v[k] for v in vs)
    return dict(seed=seed, name=name, prefix=prefix, first_birth=x["first_birth"], first_unit=end["first_unit"],
                at2400=x["active"], rest_second=y["resting"], at4800=y["active"],
                established=int(bool(y["active"] and y["resting"])),
                entered=z["active"], deep=z["deep"], width_sum=z["power"], end=end["active"],
                short=t["short",4]["active"], third=t["third",4]["active"],
                early_potential=x["potential"], early_allowed=x["admitted"],
                **{k:total(k) for k in panel.STAGES},
                rest_late=total("resting",intact[1:]), mixed_late=total("mixed",intact[1:]),
                gather_late=total("gathering",intact[1:]),
                **{k:total(k) for k in ("births","ticks","decisions","paid","empty_payers")})


def paired(cases, seeds):
    for payment in "PS":
        for rival in "AL":
            for endpoint in ("established", "end"):
                def yes(s, code):
                    return int(cases[s,payment+code][endpoint] > 0)
                stats = exact([yes(s,"T")-yes(s,rival) for s in seeds])
                yield dict(first=payment+"T", second=payment+rival, endpoint=endpoint,
                           **{key:stats[key] for key in ("wins","losses","ties","p")},
                           adjusted=min(1, 8*stats["p"]))


def totals(cases):
    for name in panel.ARMS:
        group = [v for (_,n),v in cases.items() if n==name]
        def seen(k):
            return sum(v[k]>0 for v in group)
        def total(k):
            return sum(v[k] for v in group)
        yield dict(name=name, n=len(group),
                   **{k:seen(k) for k in ("first_birth","at2400","rest_second","at4800","established",
                                         "entered","deep","end","short","third")},
                   **{k:total(k) for k in ("early_potential","early_allowed",*panel.STAGES,
                                           "rest_late","mixed_late","gather_late",
                                           "births","ticks","decisions","paid","empty_payers")})


def audit(data, seeds):
    with io.StringIO(data.decode(), newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader)==HEADER, "wrong entered-window header")
        cases, first, windows = {}, {}, []
        for seed, name, rows in restore(reader, seeds):
            t = long_analysis.validate(seed, name, rows, study=sys.modules[__name__])
            cases[seed,name] = describe(seed, name, rows[0][0], t)
            if seed == seeds[0]:
                first[name] = rows
            windows.extend(rows)
    for seed in seeds:
        for payment in "PS":
            a,b = (cases[seed,payment+code] for code in "AT")
            require(a["prefix"]==b["prefix"] and a["gather_parents_1"]==b["gather_parents_1"],
                    "changed common A/T prefix")
        for code in panel.RULES:
            a,b = (cases[seed,p+code] for p in "PS")
            require(a["first_birth"]==b["first_birth"] and a["first_unit"]==b["first_unit"],
                    "changed before payment")
    outputs = {"origins.csv": table(list(cases.values())), "totals.csv": table(list(totals(cases))),
               "paired.csv": table(list(paired(cases,seeds)))}
    raw = {"panel.csv":encode(HEADER, windows), **replay_controls(first)}
    receipt = {k:dict(bytes=len(blob), rows=blob.count(b"\n")-1, sha256=sha256(blob).hexdigest())
               for k,blob in raw.items()}
    outputs["records.json"] = (json.dumps(receipt, indent=2)+"\n").encode()
    return raw, outputs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help="check the original three simulation tables byte for byte")
    cli.add_argument("--write", type=Path, help="make a new evidence directory from --raw")
    cli.add_argument("--evidence", type=Path)
    cli.add_argument("--repeat", action="store_true", help="audit the independent 48-origin repeat")
    args = cli.parse_args()
    seeds = panel.REPEAT if args.repeat else panel.SEEDS
    if not args.evidence:
        args.evidence = HERE / ("repeat" if args.repeat else "pilot")
    if args.write and not args.raw:
        cli.error("--write requires --raw")
    data = compact(args.raw) if args.raw else join(args.evidence)
    raw, outputs = audit(data, seeds)
    outputs.update(split(data))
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
    print(f"Verified {len(seeds)} origins, {len(panel.ARMS)} arms, {len(follow.SPEC)} windows each.")
    if args.raw:
        print("All raw records and both control builds matched.")


if __name__ == "__main__":
    main()
