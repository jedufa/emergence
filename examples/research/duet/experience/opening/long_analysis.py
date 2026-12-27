"""Check complete histories, including ancestry and the copies at risk increase."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import re
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import analyze as screen, follow as f, run as r
from examples.research.duet.experience.upkeep import analyze as a


def mask(v, prefix):
    parts = [v[prefix+k] for k in "abcd"]
    a.require(all(0 <= n < 2**64 for n in parts), "founder mask out of range")
    return sum(n << (64*i) for i,n in enumerate(parts))


def check_ancestry(v, old, permitted):
    any_bits,all_bits = mask(v,"u"),mask(v,"i")
    live = v["active"]
    a.require(v["any"]==any_bits.bit_count() and v["all"]==all_bits.bit_count()
              and all_bits & ~any_bits == 0 and bool(any_bits)==bool(live)==bool(v["height"])
              and (live!=1 or any_bits==all_bits)
              and 0<=v["via"]<=live and (permitted or not v["via"]), "pedigree")
    if old and live:
        a.require(any_bits & ~mask(old,"u")==0 and mask(old,"i") & ~all_bits==0,
                  "novel ancestor or lost universal ancestor")
        a.require(old["via"]!=old["active"] or v["via"]==live, "lost universal gather ancestry")
    if not v["gather_parents"] and (not old or not old["via"]):
        a.require(not v["via"], "invented gather ancestry")
    a.require(v["height"]<=v["births"]+(old["height"] if old else 0), "impossible generation")


def validate(seed,name,rows,*,solo=False,study=f,spec=None):
    if spec is None:
        spec = f.SOLO if solo else f.SPEC
    arm,level = study.config(name)
    header = study.HEADER
    a.require(len(rows)==len(spec) and all(len(row)==len(header) for row in rows), "history size")
    a.require(re.fullmatch("[0-9a-f]{64}",rows[0][0]) and all(row[0]==rows[0][0] for row in rows),
              "prefix digest")
    t = a.validate(seed,arm,[row[-len(a.HEADER):] for row in rows],spec=spec)
    local = header[-len(r.STANDARD)]=="K"
    first = t["source",1]
    for (phase,i),row in zip(spec,rows):
        v = t[phase,i]
        old = t.get((phase,i-1)) if i>1 or phase=="source" else t["source",24]
        extra = dict(zip(header[1:-len(a.HEADER)],map(int,row[1:-len(a.HEADER)]),strict=True))
        a.require(min(extra.values())>=0 and extra["K" if local else "duration"]==level,
                  "negative observations or wrong treatment")
        v.update(extra)
        a.require(all(first[k]==v[k] for k in r.DIAG[:12]), "founder observations changed")
        if local:
            study.check_local(v,first,level)
        elif not old:
            screen.check_funnel(v,level)
        permitted = level>0 and (local or not old)
        check_ancestry(v,old,level>0)
        a.require(v["checked"]==v["decisions"] and v["resting"]+v["mixed"]+v["gathering"]==v["births"]
                  and v["parent_fees"]<=min(2*v["births"],v["paid"])
                  and (phase=="source" or not v["empty_payers"]), "accounting")
        n = v["gather_parents"]
        a.require(n==v["mixed"]+2*v["gathering"] and (not n or permitted)
                  and n==v["forage_plus"]+v["forage_minus"]+v["forage_zero"]
                  and v["forage_plus"]<=v["good"] and v["forage_minus"]<=v["bad"]
                  and n<=v["gathers"], "gathering parent")
        a.require(bool(v["grand"])==bool(v["first_grand"])
                  and v["first_grand"]<=v["start"]+v["ticks"]
                  and (not v["first_grand"] or 0<v["first_birth"]<v["first_grand"]),
                  "nonfounder tick")
        if not old:
            a.require(bool(v["first_birth"])==bool(v["births"]) and v["first_birth"]<=v["ticks"]
                      and (not v["first_gathers"] or (v["mixed"] if v["first_gathers"]==1 else v["gathering"]))
                      and 0<=v["two"]<=v["grand"]<=v["births"]
                      and (not v["active"] or v["two"]>0), "founder window")
        else:
            a.require(v["two"]-old["two"]==v["grand"]-old["grand"]==v["births"]
                      and (not v["active"] or v["births"])
                      and (v["first_grand"]==old["first_grand"] if old["first_grand"]
                           else not v["first_grand"] or v["first_grand"]>v["start"]), "ordinary descendants")
    return t


def summary(seed,name,prefix,t):
    raw = a.summary(t)
    v,w,x,y = (t[key] for key in [("source",1),("source",2),("source",24),("hard",4)])
    def intact(key):
        return sum(row[key] for (phase,i),row in t.items() if phase in ("source","hard"))
    return dict(seed=seed,name=name,prefix=prefix,
                **{k:v[k] for k in r.DIAG[:12]}, first_grand=v["first_grand"],
                early_births=v["births"], early_rest=v["resting"], grand=v["grand"], two=v["two"],
                alive2400=v["active"], later_births=w["births"], later_breeders=w["breeders"],
                alive4800=w["active"], alive57600=x["active"], alive72000=y["active"],
                short=t["short",4]["active"], third=t["third",4]["active"],
                first_unit=y["first_unit"], first_deep=y["first_deep"],
                probe_count=raw["probes"], response=raw["response"],
                flag=int(x["active"]>0 and raw["response"]>=Fraction(1,4)),
                width=raw["width"], silent=raw["silent"], empty=raw["empty"],
                deep=raw["deep"], cap=raw["cap"],
                any57600=x["any"], all57600=x["all"], via57600=x["via"], height57600=x["height"],
                any72000=y["any"], all72000=y["all"], via72000=y["via"], height72000=y["height"],
                **{k:intact(k) for k in (*r.DIAG[12:],"births","breeders","related","ticks","decisions",
                                        "paid","empty_payers","exposure","third_paths")})


AUDITS = set("""audited switches to_food to_rest other wins losses credit regret
               altered checks probes different favors avoids same weak""".split())


def restrictions(seed,name,t):
    # A fully inactive restriction must preserve all factual measurements.
    # Auditing itself is intentionally off in the private copies.
    start = t["source",24]
    for phase in ("short","third"):
        changed = 0
        first = 0
        for i in range(1,5):
            copy,actual = t[phase,i],t["hard",i]
            changed += copy["altered"]
            if any(copy[k]!=actual[k] for k in actual if k not in AUDITS):
                if not first:
                    first=i
                a.require(changed, "divergence before any score changed")
        def total(key,p):
            return sum(t[p,i][key] for i in range(1,5))
        yield dict(seed=seed,name=name,phase=phase,entered=start["active"],
                   deep=start["deep"],width=start["power"],changed_scores=changed,
                   first_different_window=first,
                   copy_steps=total("ticks",phase),intact_steps=total("ticks","hard"),
                   copy_births=total("births",phase),intact_births=total("births","hard"),
                   copy_end=t[phase,4]["active"],intact_end=t["hard",4]["active"])


def add_windows(timeline,study,name,t):
    # Raw sums have repeated agents and unequal time at risk. They describe
    # the chronology only. All paired decisions use binary world outcomes.
    fields = ("ticks","decisions","births","breeders","resting","mixed","gathering",
              "gather_parents","parent_fees","paid","empty_payers","exposure",
              "active","power","zero_width","deep","at_cap","third_paths","via")
    if study is not f:
        fields = (*fields,*study.COUNTS)
    for (phase,i),v in t.items():
        key = name,phase,i
        if key not in timeline:
            end = 2400*i if phase=="source" else 57600+3600*i
            timeline[key] = dict(name=name,phase=phase,part=i,end=end,n=0,
                                 entered=0,living=0,has_birth=0,has_rest=0,has_gather=0,
                                 has_memory=0,has_deep=0,has_third_path=0,
                                 **dict.fromkeys(fields,0))
        result = timeline[key]
        result["n"]+=1
        result["entered"]+=v["ticks"]>0
        result["living"]+=v["active"]>0
        result["has_birth"]+=v["births"]>0
        result["has_rest"]+=v["resting"]>0
        result["has_gather"]+=v["gather_parents"]>0
        result["has_memory"]+=v["power"]>0
        result["has_deep"]+=v["deep"]>0
        result["has_third_path"]+=v["third_paths"]>0
        for field in fields:
            result[field]+=v[field]


def read(path,*,study=f,seeds=None,timeline=None,branches=None):
    cases = {}
    seeds = study.SEEDS if seeds is None else seeds
    with path.open(newline="") as src:
        reader = csv.reader(src)
        a.require(next(reader,None)==study.HEADER, "header")
        for seed in seeds:
            for name in study.ARMS:
                rows = [next(reader,[]) for _ in f.SPEC]
                t = validate(seed,name,rows,study=study)
                choices = list(restrictions(seed,name,t))
                if branches is not None:
                    branches.extend(choices)
                if timeline is not None:
                    add_windows(timeline,study,name,t)
                v = summary(seed,name,rows[0][0],t)
                if study is not f:
                    study.describe(v,t)
                cases[seed,name]=v
            if study is f:
                # The fees cannot diverge before the first width-bearing child.
                for code in ("0","2400"):
                    p,s = (cases[seed,d+code] for d in ("P","S"))
                    a.require(all(p[k]==s[k] for k in [*r.DIAG[:8],"first_unit"]),
                              "payment divergence before any fee")
        a.require(next(reader,None) is None, "trailing record")
    return cases


def totals(cases,study=f):
    for name in study.ARMS:
        group = [v for (k,a1),v in cases.items() if a1==name]
        def count(key):
            return sum(v[key]>0 for v in group)
        def total(key):
            return sum(v[key] for v in group)
        result = dict(name=name,n=len(group),
                      **{k:count(k) for k in ("first_birth","first_gathers","grand","two","early_rest",
                                              "alive2400","later_births","later_breeders","alive4800",
                                              "alive57600","alive72000","short","third","first_unit",
                                              "first_deep","via57600","via72000")},
                      **{k:total(k) for k in (*r.DIAG[12:],"births","breeders","related","ticks","decisions",
                                              "paid","empty_payers","exposure","third_paths")})
        if study is f:
            result.update(flag=count("flag"),
                          flag_survived=sum(v["flag"] and v["alive72000"]>0 for v in group),
                          missing_probe=sum(v["alive57600"]>0 and not v["probe_count"] for v in group))
        else:
            study.aggregate(group,result)
        yield result


def memory(cases,branches,study=f):
    # Descriptive only. Means weight each world alive at 57,600 once.
    # An early path and a later one need not have the same ancestor.
    for name in study.ARMS:
        group = [v for (k,a1),v in cases.items() if a1==name]
        entry = [v for v in group if v["alive57600"]]
        def seen(values,key,by):
            return sum(0<v[key]<=by for v in values)

        def average(key):
            return sum(v[key] for v in entry)/len(entry) if entry else None

        result = dict(name=name,n=len(group),
                      added2400=seen(group,"first_unit",2400),added57600=seen(group,"first_unit",57600),
                      deep2400=seen(group,"first_deep",2400),deep57600=seen(group,"first_deep",57600),
                      entered=len(entry),entrants_ever_deep=seen(entry,"first_deep",57600),
                      entrants_with_deep=sum(v["deep"]>0 for v in entry),
                      entrants_half_deep=sum(2*v["deep"]>=1 for v in entry),
                      width=average("width"),silent=average("silent"),
                      deep=average("deep"),empty=average("empty"),cap=average("cap"))
        for phase in ("short","third"):
            records = [v for v in branches if v["name"]==name and v["phase"]==phase and v["entered"]]
            a.require(len(records)==len(entry),"missing copies")
            result[phase+"_changed"]=sum(v["changed_scores"]>0 for v in records)
            result[phase+"_different"]=sum(v["first_different_window"]>0 for v in records)
        yield result


def compare(cases,seeds,n,x,y,metric,other=None):
    keys = [(x,metric),(y,other or metric)]
    flags = [[int(cases[s,name][key]>0) for s in seeds] for name,key in keys]
    c = a.exact([i-j for i,j in zip(*flags)])
    c["adjusted"] = min(1,n*c["p"])
    return dict(first=x,second=y,endpoint=metric,second_endpoint=keys[1][1],
                first_count=sum(flags[0]),second_count=sum(flags[1]),**c)


def effects(cases,seeds=f.SEEDS):
    for p in ("P","S"):
        for metric in ("alive4800","alive57600","alive72000"):
            yield compare(cases,seeds,12,p+"2400",p+"0",metric)
    for metric in ("alive57600","alive72000"):
        yield compare(cases,seeds,12,"S2400","P2400",metric)
    for name in ("P2400","S2400"):
        for branch in ("short","third"):
            yield compare(cases,seeds,12,name,name,"alive72000",branch)


def select(cases,seeds=f.SEEDS):
    for endpoint in ("alive72000","alive57600"):
        for name in ("P2400","S2400"):
            for seed in seeds:
                if cases[seed,name][endpoint]:
                    return seed,name
    return seeds[0],"P2400"


def analyze(panel,out,*,study=f):
    timeline = {}
    branches = []
    cases = read(panel,study=study,timeline=timeline,branches=branches)
    out.mkdir(parents=True)
    a.write(out/"origins.csv",cases.values())
    a.write(out/"windows.csv",timeline.values())
    a.write(out/"branches.csv",branches)
    a.write(out/"memory.csv",memory(cases,branches,study))
    a.write(out/"totals.csv",totals(cases,study))
    a.write(out/"effects.csv",effects(cases) if study is f else study.effects(cases))
    return select(cases) if study is f else study.select(cases)


def verify(root,*,study=f):
    from examples.research.duet.experience.opening import replay
    root = Path(root)
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)/"tables"
        selected = analyze(root/"panel.csv",out,study=study)
        for file in out.iterdir():
            a.require(file.read_bytes()==(root/"res"/file.name).read_bytes(), "changed table "+file.name)
    if study is not f:
        study.check_controls(root)
    replay.verify(root,selected,study=study)
    if study is f:
        with (root/"res/origins.csv").open(newline="") as src:
            first_shared = next(int(v["seed"]) for v in csv.DictReader(src)
                                if v["name"]=="S2400" and int(v["alive72000"]))
        replay.verify(root,(first_shared,"S2400"),shared=True)
    print(f"Verified {len(study.SEEDS)} matched starts, four histories each and both intact replays.")


def cli(study=f):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.root,study=study)
    else:
        print("Selected",*analyze(args.root/"panel.csv",args.root/"res",study=study))


if __name__=="__main__":
    cli()
