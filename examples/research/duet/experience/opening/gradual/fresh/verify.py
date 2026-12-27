"""Reconstruct every window, validate all private branches and recompute the nine tests."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.opening import local, long_analysis
from examples.research.duet.experience.opening.gradual import audit, panel
from examples.research.duet.experience.opening.gradual.fresh import run
from examples.research.duet.experience.upkeep.analyze import exact, require

HEADER, config, check_local = run.HEADER, panel.config, local.check_local
# The older accounting routine uses "blind" for an extra private scoring
# perturbation. Remap the name only while checking. The experiment, raw
# observations and analysis tables call this branch fourth.
SPEC = [("blind" if phase=="fourth" else phase, i) for phase,i in run.SPEC]


def restore(reader):
    fields = {}
    rows = []
    for phase, part in run.SPEC:
        prev = fields.get((phase,part-1)) if part>1 or phase=="source" else fields["source",24]
        if prev is None or int(prev["active"]):
            raw = next(reader,None)
            require(raw is not None and len(raw)==len(HEADER), "missing active record")
            v = dict(zip(HEADER,raw))
            require(int(v["ticks"])>0,"empty interval in active records")
        else:
            v = dict.fromkeys(HEADER,"0")
            v.update({k:prev[k] for k in audit.CARRY})
            v.update(start=str(int(prev["start"])+int(prev["ticks"])), phase=phase, part=str(part))
        require((v["phase"],v["part"])==(phase,str(part)),"wrong interval")
        fields[phase,part]=v
        rows.append(list(v.values()))
    return rows


def validate(seed, name, rows):
    pos = HEADER.index("phase")
    require(len(rows)==len(run.SPEC) and all(len(r)==len(HEADER) and r[pos]==p
            for r,(p,i) in zip(rows,run.SPEC)), "phase mismatch")
    alias = [r[:pos]+[p]+r[pos+1:] for r,(p,i) in zip(rows,SPEC)]
    checked = long_analysis.validate(seed,name,alias,study=sys.modules[__name__],spec=SPEC)
    t = {original:checked[q] for original,q in zip(run.SPEC,SPEC)}
    for v in t.values():
        require(v["K"]==2, "wrong local law")
        require(not v["empty_payers"] or (name=="SL" and v["start"]<57600), "personal fee drift")
    return t


def branch(seed, name, t, phase):
    changed = different = 0
    for i in range(1,5):
        original, copy = t["hard",i], t[phase,i]
        changed += copy["altered"]
        if not different and any(original[k]!=copy[k] for k in original if k not in long_analysis.AUDITS):
            require(changed, "divergence before any score changed")
            different = i
    def total(k):
        return sum(t[phase,i][k] for i in range(1,5))
    return dict(seed=seed,name=name,phase=phase,entered=t["source",24]["active"],
                intact=t["hard",4]["active"],end=t[phase,4]["active"],
                changed_scores=changed, first_different_window=different,
                **{k:total(k) for k in ("ticks","decisions","births","paid")})


def describe(seed, name, t, branches):
    first, second, entry, final = (t[k] for k in (("source",1),("source",2),("source",24),("hard",4)))
    intact = [v for (phase,i),v in t.items() if phase in ("source","hard")]
    def total(k):
        return sum(v[k] for v in intact)
    return dict(seed=seed, name=name, first_birth=first["first_birth"], first_unit=final["first_unit"],
                at2400=first["active"], rest_second=second["resting"], at4800=second["active"],
                established=int(bool(second["active"] and second["resting"])),
                entered=entry["active"], deep=entry["deep"], width_sum=entry["power"],
                end=final["active"], deep_end=final["deep"],
                **{r["phase"]:r["end"] for r in branches},
                **{r["phase"]+"_changed":r["changed_scores"] for r in branches},
                **{k:total(k) for k in ("births","resting","mixed","gathering","gather_parents",
                                        "ticks","decisions","paid","empty_payers")},
                deaths=256+total("births")-final["active"])


def totals(cases, seeds):
    for name in run.ARMS:
        group = [cases[seed,name] for seed in seeds]
        def seen(k):
            return sum(v[k]>0 for v in group)
        def total(k):
            return sum(v[k] for v in group)
        yield dict(name=name,n=len(seeds),
                   **{k:seen(k) for k in ("first_birth","first_unit","at2400","rest_second",
                                          "at4800","established","entered","deep","end",
                                          "short","third","fourth")},
                   **{k:total(k) for k in ("ticks","decisions","paid","empty_payers","births",
                                            "resting","mixed","gathering","gather_parents","deaths")})


def paired(cases, seeds):
    comparisons = [("PL",metric,"SL",metric) for metric in ("established","entered","end")]
    comparisons.extend((name,"end",name,phase) for name in run.ARMS for phase in run.PHASES[:-1])
    require(len(comparisons)==9,"test count")
    for a,x,b,y in comparisons:
        result = exact([int(cases[s,a][x]>0)-int(cases[s,b][y]>0) for s in seeds])
        yield dict(first=a,first_endpoint=x,second=b,second_endpoint=y,
                   **{k:result[k] for k in ("wins","losses","ties","p")},
                   adjusted=min(1,result["p"]*len(comparisons)))


def restriction_totals(branches):
    for name in run.ARMS:
        for phase in run.PHASES[:-1]:
            sample = [v for v in branches if v["name"]==name and v["phase"]==phase]
            yield dict(name=name,phase=phase,n=len(sample),
                       entered=sum(r["entered"]>0 for r in sample),
                       any_change=sum(r["changed_scores"]>0 for r in sample),
                       changed_scores=sum(r["changed_scores"] for r in sample),
                       measured_divergence=sum(r["first_different_window"]>0 for r in sample),
                       intact_only=sum(bool(r["intact"]) and not r["end"] for r in sample),
                       copy_only=sum(bool(r["end"]) and not r["intact"] for r in sample),
                       both=sum(bool(r["end"] and r["intact"]) for r in sample))


def analyze(data,seeds=run.SEEDS,checks=run.CHECKS):
    cases, windows, alt, branches = {}, [], [], []
    with io.StringIO(data.decode(),newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader,None)==HEADER,"wrong header")
        for seed in seeds:
            for name in run.ARMS:
                rows = restore(reader)
                t = validate(seed,name,rows)
                copies = [branch(seed,name,t,phase) for phase in run.PHASES[:-1]]
                case = describe(seed,name,t,copies)
                cases[seed,name]=case
                windows.extend(rows)
                branches.extend(copies)
                if seed in checks or case["end"]:
                    alt.extend(rows)
            a,b = (cases[seed,name] for name in run.ARMS)
            require(a["first_birth"]==b["first_birth"] and a["first_unit"]==b["first_unit"],
                    "earlier payment difference")
        require(next(reader,None) is None,"trailing observation")
    raw = {"panel.csv":audit.encode(HEADER,windows),"alt.csv":audit.encode(HEADER,alt)}
    receipt = {k:dict(bytes=len(blob), rows=blob.count(b"\n")-1, sha256=sha256(blob).hexdigest())
               for k,blob in raw.items()}
    out = {"origins.csv":audit.table(list(cases.values())), "totals.csv":audit.table(list(totals(cases,seeds))),
           "branches.csv":audit.table(branches), "restrictions.csv":audit.table(list(restriction_totals(branches))),
           "paired.csv":audit.table(list(paired(cases,seeds))),
           "records.json":(json.dumps(receipt,indent=2)+"\n").encode()}
    out.update(audit.split(data))
    return raw,out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path,help="check actual independent build and complete raw observations")
    cli.add_argument("--write",type=Path,help="create a new evidence directory from --raw")
    cli.add_argument("--evidence",type=Path,default=HERE/"data")
    args = cli.parse_args()
    if args.write and not args.raw:
        cli.error("--write requires --raw")
    data = audit.compact(args.raw,HEADER) if args.raw else audit.join(args.evidence,HEADER)
    raw,out = analyze(data)
    if args.raw:
        for name, blob in raw.items():
            require((args.raw/name).read_bytes()==blob,"different raw data or control "+name)
    if args.write:
        args.write.mkdir(parents=True)
        for name,blob in out.items():
            (args.write/name).write_bytes(blob)
    else:
        require({p.name for p in args.evidence.glob("entered_*.csv")} ==
                {n for n in out if n.startswith("entered_")}, "wrong set of entered-window files")
        for name,blob in out.items():
            require((args.evidence/name).read_bytes()==blob, "different summary or observation "+name)
    print("Verified 256 paired starts, 512 intact histories and 1,536 private continuations.")
    if args.raw:
        print("All raw and alternate control rows matched.")


if __name__=="__main__":
    main()
