"""Audit each scheduled window, then compare and rank whole independent origins."""
import argparse
import csv
from fractions import Fraction
from math import comb
from pathlib import Path
from statistics import mean

if __package__:
    from .run import ARMS, HEADER, KEYS, require, schedule
else:
    from run import ARMS, HEADER, KEYS, require, schedule


def validate(seed, arm, rows, solo=False, *, spec=None, switch=None, parents=None):
    if spec is None:
        spec = schedule(arm, solo)
    require(len(spec)==len(rows), "short episode")
    parents = parents or {}
    out = {}
    for (phase, part), r in zip(spec, rows):
        require(len(r)==len(HEADER) and r[:4]==[str(seed), arm, phase, str(part)], "identity or order")
        v = dict(zip(HEADER[4:], map(int, r[4:])))
        require(min(v.values())>=0, "negative raw count")
        old = out.get((phase, part-1)) if phase=="source" or part>1 else out[parents.get(phase,("source",24))]
        t, d, a, b = [v[k] for k in ("ticks", "decisions", "active", "births")]
        duration = 2400 if phase in ("source","wait","rise") else 3600
        start = old["start"]+old["ticks"] if old else 0
        prev = old["active"] if old else 256
        require(v["start"]==start and t<=duration and (not a or t==duration)
                and t<=d<=512*t and a<=min(prev+b,512) and (bool(t)==bool(prev))
                and v["breeders"]<=b<=d//2 and v["good"]+v["bad"]<=v["gathers"]<=d
                and v["risk"]<=d, "demography")
        require(prev or not any(int(s) for s in r[7:]), "resurrection")
        for field in ("first_unit", "first_deep"):
            require(v[field]<=start+t and (not old or not old[field] or old[field]==v[field])
                    and (not v[field] or (old and old[field]) or v[field]>start), "first path")
        require((not v["first_deep"] or 0<v["first_unit"]<=v["first_deep"])
                and v["deep"]<=v["wide"]<=a-v["zero_width"] and v["at_cap"]<=v["wide"]
                and v["oldest"]<=v["largest"]<=6 and v["power"]<=6*a
                and v["power"]<=v["copied"]<=2*v["power"] and v["silent_power"]<=12*a
                and v["third_paths"]<=b and v["max_birth"]<=6
                and v["additions"]<=v["up_attempts"] and v["deletions"]<=v["down_attempts"]
                and v["up_attempts"]+v["down_attempts"]<=2*b, "inheritance")
        require(max(v["siblings"],v["parents"])<=v["related"]<=min(b,v["siblings"]+v["parents"]),
                "kinship")
        price = switch if switch and phase in ("short","switch") else arm
        x, y, f = v["exposure"], v["squared"], v["paid"]
        require(f==v["billed"] and f<=d and x<=6*d and x<=y<=6*x and x*x<=d*y
                and v["empty_payers"]<=f and v["payer_width"]<=min(x,6*(f-v["empty_payers"]))
                and v["payer_width"]>=f-v["empty_payers"] and (price!="free" or not f)
                and (price.startswith("pool") or not v["empty_payers"]), "fee")
        require(v["audited"]==v["checks"]<=d and v["probes"]<=v["checks"]
                and v["favors"]+v["avoids"]+v["same"]==v["probes"]
                and v["favors"]+v["avoids"]<=v["different"]<=v["probes"]-v["weak"]
                and v["switches"]==v["to_food"]+v["to_rest"]+v["other"]<=v["checks"]
                and v["wins"]+v["losses"]<=v["to_food"]+v["to_rest"]
                and v["wins"]<=v["credit"]<=8*v["wins"] and v["losses"]<=v["regret"]<=8*v["losses"]
                and v["altered"]<=d and not (v["altered"] if phase not in ("short","zero","third","blind") else v["checks"]),
                "decision audit")
        out[phase,part]=v
    return out


def read(path, keys=KEYS, arms=ARMS, solo=False):
    out = {}
    with Path(path).open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader,None)==HEADER, "header")
        for seed in keys:
            for arm in arms:
                rows = [next(reader, []) for _ in schedule(arm,solo)]
                out[seed,arm] = validate(seed,arm,rows,solo)
        require(next(reader,None) is None, "trailing rows")
    return out


def ratio(a,b):
    return Fraction(a,b) if b else Fraction(0)


def summary(t):
    old = t["source",24]
    live = old["active"]
    def last(name):
        return sum(t["source",j][name] for j in (22,23,24))

    def alive(phase):
        return int(t[phase,4]["active"]>0) if (phase,4) in t else None

    def total(name,phase="source"):
        return sum(v[name] for (p,i),v in t.items() if p==phase)

    return dict(
        present=live, alive=alive("hard"), end=t["hard",4]["active"],
        short=alive("short"), zero=alive("zero"), third=alive("third"),
        first_unit=old["first_unit"], first_deep=old["first_deep"],
        births=last("births"), breeders=last("breeders"),
        harvest=ratio(last("earned")-last("lost"),last("decisions")),
        safer=-ratio(last("bad"),last("good")+last("bad")), probes=last("probes"),
        response=ratio(last("favors")-last("avoids"),last("probes")),
        value=ratio(last("credit")-last("regret"),last("checks")),
        deep=ratio(old["deep"],live), width=ratio(old["power"],live),
        silent=ratio(old["silent_power"],2*live), empty=ratio(old["zero_width"],live),
        cap=ratio(old["at_cap"],live), sample=last("checks"), switches=last("switches"),
        food_switch=last("to_food")+last("to_rest"), win=last("wins"), loss=last("losses"),
        paid=total("paid"), exposure=total("exposure"), decisions=total("decisions"),
        payer_width=total("payer_width"), empty_payers=total("empty_payers"),
        experienced=ratio(total("paid"),total("decisions")),
        late_fee=ratio(last("paid"),last("decisions")), kin=ratio(total("related"),total("births")),
        related=total("related"), parents=total("parents"), siblings=total("siblings"),
        all_births=total("births"), all_breeders=total("breeders"),
        hard_breeders=total("breeders","hard"), hard_births=total("births","hard"),
        hard_ticks=total("ticks","hard"), hard_moves=total("decisions","hard"))


def exact(xs):
    up,down = sum(x>0 for x in xs),sum(x<0 for x in xs)
    n = up+down
    p = min(1,2*sum(comb(n,k) for k in range(min(up,down)+1))/2**n)
    return dict(wins=up,losses=down,ties=len(xs)-n,mean_difference=mean(xs) if xs else None,
                p=p,adjusted=min(1,p*16))


def contrasts(rows):
    for denom in (128,32):
        pairs = [(rows[k,"own"+str(denom)],rows[k,"pool"+str(denom)],rows[k,"free"]) for k in KEYS]
        for branch in ("short","zero","third"):
            yield dict(denom=denom,test="own_less_"+branch,
                       **exact([a["alive"]-a[branch] for a,b,c in pairs]))
        for metric in ("value","response"):
            yield dict(denom=denom,test=metric,**exact([a[metric] for a,b,c in pairs]))
        yield dict(denom=denom,test="pool_less_own_width",
                   **exact([b["width"]-a["width"] for a,b,c in pairs if a["present"] and b["present"]]))
        for i,comp in enumerate(("free","pool")):
            yield dict(denom=denom,test=comp+"_less_own_survival",
                       **exact([(b if i else c)["alive"]-a["alive"] for a,b,c in pairs]))


RANK = ("births","breeders","harvest","safer","response","value","deep","width")


def rank(rows,arm):
    pos,neg = [[v for (k,a),v in rows.items() if a==arm and v["present"] and v["alive"]==y]
               for y in (1,0)]
    for name in RANK:
        scores = [2*int(p[name]>n[name])+int(p[name]==n[name]) for p in pos for n in neg]
        yield dict(arm=arm,metric=name,survived=len(pos),died=len(neg),
                   correct=scores.count(2),tied=scores.count(1),incorrect=scores.count(0),
                   probability=ratio(sum(scores),2*len(scores)) if scores else None,
                   alive_mean=mean(x[name] for x in pos) if pos else None,
                   extinct_mean=mean(x[name] for x in neg) if neg else None)


def display(x):
    return f"{float(x):.12g}" if isinstance(x,(Fraction,float)) else x


def write(path, records):
    rows = list(records)
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k:display(v) for k,v in r.items()})


def analyze(panel, directory):
    data = read(panel)
    rows = {k:summary(v) for k,v in data.items()}
    directory.mkdir(parents=True)
    write(directory/"origins.csv",(dict(seed=k,arm=a,**v) for (k,a),v in rows.items()))
    write(directory/"effects.csv",contrasts(rows))
    write(directory/"rank.csv",(r for arm in ARMS for r in rank(rows,arm)))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("directory",type=Path)
    args = cli.parse_args()
    analyze(args.panel,args.directory)
