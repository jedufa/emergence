"""Audit the three original pressure settings and two reachable boundary settings."""
import argparse
from fractions import Fraction
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.aperiodic.duration import fisher
from examples.research.duet.experience.fertility.run import SEEDS, ARMS, EXTRA, FRESH
from examples.research.duet.experience.upkeep import analyze as a


def records(panel, arms, seeds=SEEDS):
    data = a.read(panel,seeds,arms)
    scores = {}
    for key, raw in data.items():
        s = a.summary(raw)
        a.require(not sum(v["paid"] for v in raw.values()),"unexpected charge")
        ticks = sum(raw["source",i]["ticks"] for i in range(1,25))
        if key[1]=="90":
            a.require(not s["all_births"] and not s["present"],"unreachable founder reproduced")
        scores[key] = dict(s,early_births=sum(raw["source",i]["births"] for i in (1,2,3)),
                           early_breeders=sum(raw["source",i]["breeders"] for i in (1,2,3)),
                           died=256+s["all_births"]-s["present"],mild_ticks=ticks,
                           population=a.ratio(s["decisions"],57600),reached=int(s["first_deep"]>0),
                           flag=int(s["response"]>=Fraction(1,4)))
    return scores


def effects(rows, extra):
    comparisons = (("65","60"),("66","60")) if extra else (("90","60"),("60","40"),("90","40"))
    def test(name, lhs, rhs, values):
        result = a.exact(values)
        result["adjusted"] = min(1,result["p"]*(8 if extra else 12))
        return dict(series="boundary" if extra else "initial",test=name,first=lhs,second=rhs,**result)
    for high,low in comparisons:
        for metric in ("all_births","response","alive"):
            x,y = (low,high) if metric=="all_births" else (high,low)
            yield test(metric,x,y,[rows[s,x][metric]-rows[s,y][metric] for s in SEEDS])
    for arm in EXTRA if extra else ARMS:
        yield test("intact",arm,arm+"_short",[rows[s,arm]["alive"]-rows[s,arm]["short"] for s in SEEDS])


def forecasts(rows):
    for arm in EXTRA:
        r = fisher([rows[k,arm]["flag"] for k in SEEDS],[rows[k,arm]["alive"] for k in SEEDS])
        rate = lambda x,y: Fraction(x,y) if y else None
        high = rate(r["flagged_success"],r["flagged"])
        low = rate(r["other_success"],r["other"])
        yield dict(arm=arm,**r,flag_rate=high,other_rate=low,
                   difference=high-low if high is not None and low is not None else None,
                   adjusted=min(1,r["p"]*2))


def rankings(rows,arm):
    yield from a.rank(rows,arm)
    swapped = {key:dict(v,births=v["early_births"],breeders=v["early_breeders"])
               for key,v in rows.items()}
    for r in a.rank(swapped,arm):
        if r["metric"] in ("births","breeders"):
            yield dict(r,metric="early_"+r["metric"])


def fresh(root,out):
    data = records(root/"panel.csv",ARMS[:2],FRESH)
    tests = []
    for metric in ("all_births","response","alive"):
        first,second = ("40","60") if metric=="all_births" else ("60","40")
        counts = a.exact([data[k,first][metric]-data[k,second][metric] for k in FRESH])
        counts["adjusted"] = min(1,3*counts["p"])
        tests.append(dict(test=metric,first=first,second=second,**counts))
    out.mkdir(parents=True)
    a.write(out/"origins.csv",(dict(seed=k,arm=arm,**v) for (k,arm),v in data.items()))
    a.write(out/"effects.csv",tests)
    a.write(out/"rank.csv",(r for arm in ARMS[:2] for r in rankings(data,arm)))


def analyze(root,out):
    data = {**records(root/"panel.csv",ARMS),**records(root/"boundary.csv",EXTRA)}
    out.mkdir(parents=True)
    a.write(out/"origins.csv",(dict(seed=k,arm=arm,**v) for (k,arm),v in data.items()))
    a.write(out/"effects.csv",(r for extra in (False,True) for r in effects(data,extra)))
    a.write(out/"rank.csv",(r for arm in ARMS+EXTRA for r in rankings(data,arm)))
    a.write(out/"forecast.csv",forecasts(data))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--fresh",action="store_true")
    args = cli.parse_args()
    (fresh if args.fresh else analyze)(args.root,args.out)
