"""Check causal stage counts, redraw tables and score the 13 establishment contrasts."""
import argparse
import csv
from pathlib import Path
import re
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import run as r
from examples.research.duet.experience.upkeep import analyze as a

SPEC = [("source",1),("source",2)]
TIMES = r.DIAG[:7]


def check_funnel(v, duration):
    a.require(all(0 <= v[k] <= 512 for k in TIMES), "founder step")
    a.require(v["spent"]+v["hurt"]+v["old"] == 256 and v["overlap"] <= 256, "founder deaths")
    a.require(not v["first_gathers"] or (duration and v["first_birth"] and v["first_gathers"] <= 2),
              "first parents")
    for event, previous in (("adjacent","rich"), ("rest","adjacent"), ("with_gather","adjacent"),
                            ("eligible","adjacent"), ("mutual","eligible"), ("first_birth","mutual")):
        a.require(not v[event] or 0 < v[previous] <= v[event], "birth event order")
    first = v["first_birth"] or 512
    a.require(max(v[k] for k in TIMES) <= first, "count after first birth")
    choices = [v["rest"]] + ([v["with_gather"]] if duration else [])
    a.require(v["eligible"] == min((x for x in choices if x), default=0), "allowed actions")
    a.require(v["eligible"] == v["mutual"], "minimum-ID reciprocal choice")
    if v["first_birth"]:
        key = "with_gather" if v["first_gathers"] else "rest"
        a.require(0 < v[key] <= v["first_birth"], "birth action eligibility")


def validate(seed, layout, duration, rows):
    a.require(len(rows) == 2 and all(len(rec)==len(r.HEADER) for rec in rows), "history size")
    a.require(all(rec[1+len(r.DIAG)]==str(duration) for rec in rows), "duration")
    a.require(re.fullmatch("[0-9a-f]{64}",rows[0][0]) and rows[1][0]==rows[0][0], "prefix digest")
    source = [rec[-len(a.HEADER):] for rec in rows]
    values = a.validate(seed,layout,source,spec=SPEC)
    prev = None
    for part, rec in enumerate(rows,1):
        extra = dict(zip([*r.DIAG,*r.STANDARD[:4]],map(int,rec[1:-len(a.HEADER)]),strict=True))
        a.require(min(extra.values())>=0, "negative observations")
        v = values["source",part]
        v.update(extra)
        check_funnel(v,duration)
        a.require(v["checked"]==v["decisions"] and v["resting"]+v["mixed"]+v["gathering"]==v["births"]
                  and v["parent_fees"]<=min(2*v["births"],v["paid"]), "accounting")
        n = v["gather_parents"]
        a.require(n==v["mixed"]+2*v["gathering"] and (not n or (part==1 and duration))
                  and n==v["forage_plus"]+v["forage_minus"]+v["forage_zero"]
                  and v["forage_plus"]<=v["good"] and v["forage_minus"]<=v["bad"]
                  and n<=v["gathers"], "gathering parent")
        a.require(v["first_grand"]<=v["start"]+v["ticks"]
                  and (not v["first_grand"] or 0<v["first_birth"]<v["first_grand"]), "nonfounder tick")
        if part==1:
            a.require(bool(v["first_birth"])==bool(v["births"]) and v["first_birth"]<=v["ticks"]
                      and (not v["first_gathers"] or (v["mixed"] if v["first_gathers"]==1 else v["gathering"]))
                      and 0<=v["two"]<=v["grand"]<=v["births"]
                      and (v["active"]==0 or v["two"]>0), "founder window")
        else:
            a.require(all(v[k]==prev[k] for k in r.DIAG[:12]), "founder observations changed")
            a.require(v["two"]-prev["two"]==v["grand"]-prev["grand"]==v["births"]
                      and (not v["active"] or v["births"])
                      and (v["first_grand"]==prev["first_grand"] if prev["first_grand"]
                           else not v["first_grand"] or v["first_grand"]>v["start"]), "ordinary descendants")
        a.require(bool(v["grand"])==bool(v["first_grand"]), "missing nonfounder tick")
        prev = v
    x,y = values.values()
    return dict(seed=seed, layout=layout, duration=duration, prefix=rows[0][0],
                **{k:x[k] for k in r.DIAG}, first_grand=x["first_grand"], first_unit=y["first_unit"],
                births=x["births"], grand=x["grand"], two=x["two"], alive2400=x["active"],
                later_births=y["births"], later_breeders=y["breeders"], alive4800=y["active"],
                elapsed=y["start"]+y["ticks"], decisions=x["decisions"]+y["decisions"],
                paid=x["paid"]+y["paid"])


def read(path, seeds=r.SEEDS):
    cases = {}
    controls = []
    ordinary = []
    with path.open(newline="") as src:
        reader = csv.reader(src)
        a.require(next(reader,None)==r.HEADER, "header")
        for seed in seeds:
            for name in r.TYPES:
                for duration in r.DURATIONS:
                    rows = [next(reader,[]) for _ in SPEC]
                    cases[seed,name,duration] = validate(seed,name,duration,rows)
                    if seed in r.CHECKS:
                        controls.extend(rows)
                        if not duration:
                            ordinary.extend(row[-len(r.STANDARD):] for row in rows)
                small,large = (cases[seed,name,t] for t in (512,2400))
                a.require(all(small[k]==large[k] for k in ["prefix",*r.DIAG[:12]]), "mismatched opening")
        a.require(next(reader,None) is None, "trailing record")
    return cases,controls,ordinary


def totals(cases):
    for name in r.TYPES:
        for duration in r.DURATIONS:
            group = [v for (k,a1,d),v in cases.items() if a1==name and d==duration]
            def count(key):
                return sum(v[key]>0 for v in group)
            def total(key):
                return sum(v[key] for v in group)
            yield dict(layout=name,duration=duration,n=len(group),
                       **{k:count(k) for k in (*TIMES,"grand","two","alive2400","later_births",
                                              "later_breeders","alive4800")},
                       first_gather_parent=count("first_gathers"),
                       **{k:total(k) for k in (*r.DIAG[8:],"births","elapsed","decisions","paid")},
                       ordinary_births=total("later_births"))


def effects(cases,seeds=r.SEEDS):
    def contrast(x,y,metric):
        flags = [[int(cases[s,group,duration][metric]>0) for s in seeds] for group,duration in (x,y)]
        c = a.exact([i-j for i,j in zip(*flags)])
        c["adjusted"] = min(1,13*c["p"])
        return dict(first=f"{x[0]}_{x[1]}",second=f"{y[0]}_{y[1]}",endpoint=metric,
                    first_count=sum(flags[0]),second_count=sum(flags[1]),**c)

    for name in r.TYPES:
        for duration in (512,2400):
            if duration==512:
                yield contrast((name,duration),(name,0),"first_birth")
            for endpoint in ("two","alive4800"):
                yield contrast((name,duration),(name,0),endpoint)
    for duration in r.DURATIONS:
        yield contrast(("paired",duration),("independent",duration),"alive4800")


def conditional(cases):
    # Descriptive groups chosen after seeing the screen. No paired tests.
    for name in r.TYPES:
        for duration in r.DURATIONS:
            group = [v for (k,a1,d),v in cases.items() if a1==name and d==duration]
            for label,subset in [
                ("no_control_birth",[v for v in group if not cases[v["seed"],name,0]["births"]]),
                ("birth_no_rest_pair",[v for v in group if v["births"] and not v["resting"]]),
                ("rest_pair",[v for v in group if v["resting"]]),
                ("at_closure_2400",[v for v in group if v["alive2400"]]),
            ]:
                yield dict(layout=name,duration=duration,subset=label,n=len(subset),
                           **{k:sum(v[k]>0 for v in subset) for k in (
                               "with_gather","first_birth","grand","two","alive2400",
                               "later_births","later_breeders","alive4800")})


def analyze(panel,out):
    cases,controls,ordinary = read(panel)
    out.mkdir(parents=True)
    a.write(out/"origins.csv",cases.values())
    a.write(out/"totals.csv",totals(cases))
    a.write(out/"effects.csv",effects(cases))
    a.write(out/"conditional.csv",conditional(cases))
    return controls,ordinary


def verify(root):
    root = Path(root)
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)/"tables"
        controls,ordinary = analyze(root/"panel.csv",out)
        for f in out.iterdir():
            a.require(f.read_bytes()==(root/"res"/f.name).read_bytes(), "changed table "+f.name)
        for name,expected in (("alt",[r.HEADER,*controls]),("clean",[r.STANDARD,*ordinary])):
            with (root/(name+".csv")).open(newline="") as src:
                a.require(list(csv.reader(src))==expected, "different "+name+" build")
    print("Verified 256 matched starts, both 512-step prefixes, 13 contrasts and 64 control histories.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    if args.verify:
        verify(args.root)
    else:
        analyze(args.root/"panel.csv",args.root/"res")
