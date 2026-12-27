"""Seed-level estimates, frozen comparisons, screening and per-state shadow allocation."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.gate.run import (SEEDS,TIMING,CELLS,TIMED,
    KNOWN,SAME,OBS,read,a)
from examples.research.duet.experience.gate.reciprocal import totals


def label(cell):
    return "_".join(map(str,cell))


def origin(case,table):
    seed,h,t,cap,n = case
    b = a.summary(table)
    b["late_checks"] = b.pop("sample")
    w = [table["source",i] for i in range(1,25)]
    early,late,src = [totals(x) for x in (w[:12],w[12:],w)]
    final = totals(w[-3:])
    num = src["births"]
    rate = a.ratio
    alive = b["present"]
    a.require(src["new_parent"]==src["dead_new_parent"]+w[-1]["living_new"],"parent cohort")
    a.require(src["died"]==num+256-alive,"deaths")
    a.require(src["sample"]>0 or not alive,"missing all snapshots")
    values = {k:src[k] for k in (
        "died under30 young old dead_parent dead_new_parent starvation lifespan new_parent "
        "successors both live rest ready edges directed mutual sites winners free_before "
        "free_after full reserves below older sample waste inhibited resource"
    ).split()}
    return dict(seed=seed,arm=label(case[1:]),early=h,late=t,limit=cap,neighbors=n,
                **b,**values,denied=src["winners"]-num,no_site=src["mutual"]-src["sites"],
                contested=src["sites"]-src["winners"],unmatched=src["directed"]-2*src["mutual"],
                isolated=src["ready"]-src["directed"],other=src["live"]-src["rest"],
                too_low=src["rest"]-src["ready"],vacant=rate(src["free_after"],src["ticks"]),
                full_fraction=rate(src["full"],src["ticks"]),
                mean_reserve=rate(src["reserves"],2*num),
                leader_reserve=rate(src["older"],num),
                share_below=rate(src["below"],2*num),
                births1=early["births"],births2=late["births"],
                rate1=rate(early["births"],early["decisions"]),
                rate2=rate(late["births"],late["decisions"]),
                rate=rate(num,src["decisions"]),
                density=rate(src["decisions"],57600*cap),
                birth_fraction=rate(src["new_parent"],num),
                edge_rate=rate(src["edges"],src["decisions"]),
                food=rate(src["earned"]-src["lost"],src["decisions"]),
                final_turnover=rate(final["births"],final["decisions"]),
                waste_per_site=rate(src["waste"],src["sample"]*1024),
                waste_32_fraction=rate(src["inhibited"],src["sample"]*1024),
                food_per_site=rate(src["resource"],src["sample"]*1024),
                flag=int(b["response"]>=Fraction(1,4)),extinction=None if b["alive"] else
                (src["ticks"]+b["hard_ticks"]))


def test(name,values,factor):
    q=a.exact(values)
    q["adjusted"]=min(1,q["p"]*factor)
    return dict(effect=name,**q)


def factors(data):
    def contrast(index,metric,sign=1):
        high=max(c[index] for c in CELLS)
        return [sign*sum((1 if c[index]==high else -1)*data[(seed,)+c][metric] for c in CELLS)
                * Fraction(1,4) for seed in SEEDS]

    for index,name in ((0,"threshold"),(2,"limit"),(3,"neighbors")):
        for metric in ("all_births","response","alive"):
            orientation = -1 if index==0 and metric=="all_births" else 1
            yield test(name+"_"+metric,contrast(index,metric,orientation),12)
    yield test("limit_more_denials_384",contrast(2,"denied",-1),12)
    yield test("neighbors_edge_rate",contrast(3,"edge_rate"),12)
    yield test("intact_minus_short",[mean(Fraction(r["alive"]-r["short"]) for r in
        (data[(s,)+c] for c in CELLS)) for s in SEEDS],12)


def sequence(data):
    def ms(seed,name):
        return [data[(seed,)+c][name] for c in TIMED]

    for metric in ("alive","response"):
        pairs = [ms(s,metric) for s in TIMING]
        shift = [((c+d-a-b)*Fraction(1,2),(b+d-a-c)*Fraction(1,2),c-b,d-a)
                 for a,b,c,d in pairs]
        for j,k in enumerate(("early","late","early_minus_late","constant")):
            yield test(k+"_"+metric,[x[j] for x in shift],10)
    for k in ("births1","births2"):
        yield test("easier_more_"+k,[ms(s,k)[0]-ms(s,k)[3] for s in TIMING],10)


def setting(rows):
    for k in sorted({v["arm"] for v in rows.values()}):
        group = [v for v in rows.values() if v["arm"]==k]
        living = [v for v in group if v["present"]]
        pos,neg = ([v for v in living if v["alive"]==y] for y in (1,0))
        pairs=len(pos)*len(neg)
        summary=dict(arm=k,n=len(group),at_risk=len(living),survive=len(pos),
                     restricted=sum(v["short"] for v in group),
                     tp=sum(v["flag"] for v in pos),fp=sum(v["flag"] for v in neg),
                     fn=sum(1-v["flag"] for v in pos),tn=sum(1-v["flag"] for v in neg),
                     pairs=pairs)
        for metric,sign in (("response",1),("harvest",1),("final_turnover",-1)):
            scores=[sign*(p[metric]-n[metric]) for p in pos for n in neg]
            summary["rank_"+metric] = (Fraction(sum(2*(x>0)+(x==0) for x in scores),2*pairs)
                                        if pairs else None)
        for field in ("all_births","births1","births2","new_parent","rate1","rate2","rate",
                      "density","response","harvest","final_turnover","width","deep","food",
                      "birth_fraction","edge_rate","vacant","full_fraction","mean_reserve",
                      "leader_reserve","share_below","kin","waste_per_site","waste_32_fraction",
                      "food_per_site","denied","no_site","contested","isolated","unmatched",
                      "hard_ticks"):
            summary[field] = mean(x[field] for x in group)
        yield summary


def local(data):
    for case,table in data.items():
        seed,h,t,cap,n=case
        for period,minimum in enumerate((h,t)):
            w=[table["source",i] for i in range(1+12*period,13+12*period)]
            values=totals(w)
            actual=values[f"alt_{minimum}_{n}_births"]
            for code in SAME:
                alt={k:values["alt_"+code+"_"+k] for k in OBS}
                a.require(alt["same_leader"]<=actual,"more accepted common leaders than actual")
                yield dict(seed=seed,source=label(case[1:]),half=period+1,
                           actual=f"{minimum}_{n}",alternative=code,ticks=values["sample"],
                           actual_births=actual,**alt,
                           lost_pairs=actual-alt["same_pair"],new_pairs=alt["births"]-alt["same_pair"])


def interactions(data):
    """History 60 minus 40 under each constraint, no secondary significance tests."""
    for cap in (384,512):
        for n in (4,8):
            low,high=([data[s,h,h,cap,n] for s in SEEDS] for h in (40,60))
            for metric in ("all_births","ready","edges","winners","denied","food","new_parent",
                           "response","alive"):
                v=[y[metric]-x[metric] for x,y in zip(low,high,strict=True)]
                yield dict(limit=cap,neighbors=n,metric=metric,positive=sum(x>0 for x in v),
                           negative=sum(x<0 for x in v),ties=v.count(0),mean=mean(v))


def check_controls(path):
    with path.open(newline="") as src:
        actual=list(csv.DictReader(src))
    a.require(len(actual)==4,"expected four trajectory checks")
    for j,h in enumerate((40,60)):
        x,y=actual[j],actual[j+2]
        a.require(x["reference"]=="0" and dict(x,reference="1")==y and x["minimum"]==str(h)
                  and x["measurements"]==KNOWN[h] and int(x["tape_bytes"])>0
                  and len(bytes.fromhex(x["tape"]))==32,"trajectory mismatch")


def analyze(panel,out,timing=False):
    data=read(panel,timing)
    result={k:origin(k,t) for k,t in data.items()}
    out.mkdir(parents=True)
    a.write(out/"origins.csv",result.values())
    a.write(out/"arms.csv",setting(result))
    a.write(out/"effects.csv",(sequence if timing else factors)(result))
    a.write(out/"static.csv",local(data))
    if not timing:
        a.write(out/"interactions.csv",interactions(result))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--timing",action="store_true")
    args=cli.parse_args()
    analyze(args.panel,args.out,args.timing)
