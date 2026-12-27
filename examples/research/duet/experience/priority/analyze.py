"""Check held-fixed comparisons and consequences in the same 40 matched origins."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.priority import run
from examples.research.duet.experience.priority.run import RULES, SEEDS, a
from examples.research.duet.experience.gate import analyze as base


def record(key,table):
    seed,h,m=key
    r=base.origin(run.baseline(seed,h),table)
    cols="excess_ticks binding scarce replaced native_age age seats".split()
    data={name:None for name in cols+["mean_age","reference_age","age_shift","displaced"]}
    if m:
        v=base.totals([table["source",i] for i in range(1,25)])
        data.update({name:v[name] for name in cols})
        b=v["seats"]
        a.require(b==r["all_births"] and b>0,"missing mild births")
        data.update(mean_age=Fraction(v["age"],b),reference_age=Fraction(v["native_age"],b),
                    age_shift=Fraction(v["age"]-v["native_age"],b),
                    displaced=Fraction(v["replaced"],b))
    return dict(r,arm=f"{RULES[m]}_{h}",rule=RULES[m],**data)


def effects(data):
    for m in (1,2):
        def dif(s,h,k):
            # Leader age is compared on identical opportunities. Other outcomes
            # contrast complete matched trajectories.
            row=data[s,h,m]
            return row[k] if k=="age_shift" else row[k]-data[s,h,0][k]
        for k in ("age_shift","birth_fraction","response","alive"):
            values=[(dif(s,40,k)+dif(s,60,k))*Fraction(1,2) for s in SEEDS]
            yield base.test(RULES[m]+"_"+k,values,10)
        values=[dif(s,60,"alive")-dif(s,40,"alive") for s in SEEDS]
        yield base.test(RULES[m]+"_interaction",values,10)


def groups(rows):
    for h in (40,60):
        for m,rule in enumerate(RULES):
            group=[rows[s,h,m] for s in SEEDS]
            def avg(k):
                return mean(r[k] for r in group) if group[0][k] is not None else None
            yield dict(threshold=h,rule=rule,n=len(group),
                       alive=sum(x["alive"] for x in group), short=sum(x["short"] for x in group),
                       **{k:avg(k) for k in """response birth_fraction all_births food kin
                           parents siblings denied full_fraction excess_ticks binding scarce
                           replaced displaced mean_age reference_age age_shift""".split()})


def controls(root,allocation):
    base.check_controls(allocation/"controls.csv")
    def rows(path):
        with path.open(newline="") as src:
            return list(csv.DictReader(src))
    a.require(rows(root/"controls.csv")==rows(allocation/"controls.csv")[:2],"changed control tape")


def analyze(root,allocation,out):
    controls(root,allocation)
    data=run.read(root/"panel.csv")
    old=run.gate.read(allocation/"panel.csv")
    for seed in SEEDS:
        for h in (40,60):
            data[seed,h,0]=old[run.baseline(seed,h)]
    result={k:record(k,v) for k,v in sorted(data.items())}
    out.mkdir(parents=True)
    a.write(out/"origins.csv",result.values())
    a.write(out/"effects.csv",effects(result))
    a.write(out/"arms.csv",groups(result))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("priority",type=Path)
    cli.add_argument("allocation",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    analyze(args.priority,args.allocation,args.out)
