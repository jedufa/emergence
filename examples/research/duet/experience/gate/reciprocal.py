"""Check the first and second half of observed mating histories and paired futures."""
from fractions import Fraction
from pathlib import Path
import argparse
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.gate.futures import read, FRESH, a


def compare(survived):
    v = {k: [] for k in ("history_at_40","future_40_after_40","future_40_after_60","unchanged","interaction")}
    for seed in FRESH:
        aa, ab, ba, bb = [survived[seed,h,f] for h in ("40","60") for f in ("40","60")]
        for values, d in zip(v.values(), (ba-aa, aa-ab, ba-bb, bb-aa, bb-ab-ba+aa), strict=True):
            values.append(d)
    for name,xs in v.items():
        stats = a.exact(xs)
        stats["adjusted"] = min(1,5*stats["p"])
        yield dict(effect=name, **stats, **{f"n{i:+}":xs.count(i) for i in range(-2,3)})


def split(left,right):
    """Exact midpoint-rate decomposition. All original mild sources are living."""
    x,y = left["decisions"],right["decisions"]
    l,r = Fraction(left["births"],x),Fraction(right["births"],y)
    volume = (x-y)*(l+r)/2
    rate = (l-r)*(x+y)/2
    a.require(volume+rate==left["births"]-right["births"],"birth difference")
    return volume, rate


def totals(block):
    return {k:sum(r[k] for r in block) for k in block[0]}


def decompose(data):
    for seed in FRESH:
        x,y = [[data[seed,h]["60"]["source",i] for i in range(1,25)] for h in ("40","60")]
        for tag,i,j in [("full",0,24),("first",0,12),("second",12,24)]:
            left,right = totals(x[i:j]),totals(y[i:j])
            volume,rate = split(left,right)
            fine = sum(split(l,r)[0] for l,r in zip(x[i:j],y[i:j],strict=True))
            extra = {}
            for k,v in (("40",left),("60",right)):
                extra.update({f"{name}_{k}":v[name] for name in
                              ("decisions","births","breeders","parents","siblings","related")})
                extra["food_"+k] = Fraction(v["earned"]-v["lost"],v["decisions"])
                extra["rate_"+k] = Fraction(v["births"],v["decisions"])
            yield dict(seed=seed,block=tag,excess=left["births"]-right["births"],
                       volume=volume,rate=rate,window_volume=fine,**extra)


def summarize(data):
    for seed, pair in data.items():
        for future, table in pair.items():
            mild = a.summary(table)
            for phase in ("hard","short","low"):
                v = totals([table[phase,i] for i in range(1,5)])
                end = table[phase,4]["active"]
                yield dict(seed=seed[0],history=seed[1],future=future,phase=phase,
                           start=mild["present"],mild_response=mild["response"],
                           alive=int(end>0),end=end,ticks=v["ticks"],
                           extinction=None if end else 57600+v["ticks"],
                           births=v["births"],decisions=v["decisions"],
                           risk=v["risk"],bad=v["bad"],good=v["good"])


def analyze(panel,out):
    data = read(panel)
    rows = list(summarize(data))
    survived = {(r["seed"],r["history"],r["future"]):r["alive"] for r in rows if r["phase"]=="hard"}
    out.mkdir(parents=True)
    a.write(out/"origins.csv",rows)
    a.write(out/"effects.csv",compare(survived))
    a.write(out/"halves.csv",decompose(data))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    analyze(args.panel,args.out)
