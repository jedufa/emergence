"""Reproduce the agreement and post-action feedback tables from checked CSV files."""
import argparse
from pathlib import Path
if __package__:
    from . import compare, panel, tables
    from .experience import confirm, transport, earned, pair, stationary, payment, moderate
else:
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    from examples.research.duet import compare, panel, tables
    from examples.research.duet.experience import confirm, transport, earned, pair, stationary, payment, moderate


def vectors(out, data, effects):
    first=next(iter(data.values()))
    tables.write(out/"origins.csv",[
        dict(seed=seed,host=first["host"][i],**{k:v[i] for k,v in effects.items()})
        for i,seed in enumerate(first["seed"])])


def actions(x):
    return dict(n=len(x["alive"]),survived=int(sum(x["alive"]>0)),
                capacity=int(sum(x["alive"]==512)),mean_population=x["alive"].mean(),
                mean_breeders=x["breeders"].mean(),mean_births=x["births"].mean(),
                mean_net=(x["earned"]-x["lost"]).mean(),decisions=x["decisions"].sum(),
                spoilage=tables.ratio(x["bad"].sum(),(x["bad"]+x["good"]).sum()))


def agreement(source,out):
    d=compare.load(source)
    vectors(out,d,compare.effects(d))
    arms=[]
    probes=[]
    for (profile,cost,label),x in d.items():
        ids=dict(profile=profile,cost=cost,stage=label)
        if label.endswith("probe"):
            if label=="cut_probe" and any(x[f"mask{m}"].sum() for m in range(16) if m not in (0,5,10,15)):
                raise ValueError("cut with apparent effect of the older sign")
            probes.append(dict(**ids,
                **{k+"_origins":sum(x[k]>0) for k in ("decodes","any","all","majority")},
                **{k:x[k].sum() for k in ("decodes","any","all","majority","bins")},
                strict=x["mask9"].mean()/panel.DEN,**{f"mask{j}":x[f"mask{j}"].sum() for j in range(16)}))
        else:
            arms.append(dict(**ids,**actions(x),**{
                "gather_"+k:tables.ratio(x["g"+k].sum(),x[k].sum()) for k in ["gg","gb","bg","bb"]}))
    tables.write(out/"arms.csv",arms)
    tables.write(out/"probes.csv",probes)
    tables.write(out/"founder_counts.csv",[
        dict(seed=seed,host=x["host"][i],a=x["a"][i],b=x["b"][i],profile=profile,cost=cost,
             probe=label,decodes=x["decodes"][i],exact_any=x["any"][i],exact_all=x["all"][i],
             majority=x["majority"][i],strict=x["mask9"][i]/panel.DEN,
             transfer=int(d[profile,cost,"intact"]["alive"][i]>0))
        for (profile,cost,label),x in d.items() if cost>=0 and label.endswith("probe")
        for i,seed in enumerate(x["seed"])])


def feedback(source,out,study):
    d=study.load(source,source.with_name("pair.csv")) if study is payment else study.load(source)
    vectors(out,d,study.effects(d))
    arms=[]
    for k,x in d.items():
        if k=="probe":
            continue
        arms.append(dict(stage=k,**actions(x),mean_ticks=x["ticks"].mean(),
            local_risk=tables.ratio(x["bad_sites"].sum(),x["decisions"].sum()),
            risky_attempts=tables.ratio(x["risky_attempts"].sum(),x["gathers"].sum()),
            **{"gather_after_"+s:tables.ratio(x["after_"+s].sum(),x["prev_"+s].sum())
               for s in ("pos","zero","neg")}))
    tables.write(out/"arms.csv",arms)
    if study is pair:
        x=d["2_own"]
        response=study.effects(d)["live"]
        tables.write(out/"audit.csv",[
            dict(seed=seed,host=x["host"][i],survived=int(x["alive"][i]>0),
                 **{k:x[k][i] for k in pair.HEADER[-6:]},
                 difference=response[i])
            for i,seed in enumerate(x["seed"])])
    if study is confirm:
        x=d["own"]
        response=study.effects(d)["response"]
        tables.write(out/"audit.csv",[
            dict(seed=seed,host=x["host"][i],survived=int(x["alive"][i]>0),
                 **{k:x[k][i] for k in confirm.HEADER[-6:]},
                 difference=response[i])
            for i,seed in enumerate(x["seed"])])
        v=d["probe"]
        tables.write(out/"probes.csv",[
            dict(age=t,**{k:v[f"{k}_{t}"].mean()/1792 for k in ("neg","zero","pos")})
            for t in (1,2,4,8,16)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",choices=["agreement","personal","conserve","earned","pair","stationary","payment","moderate"])
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.study=="agreement":
        agreement(args.source,args.output)
    else:
        studies={"personal":confirm,"conserve":transport,"earned":earned,"pair":pair,"stationary":stationary,"moderate":moderate,"payment":payment}
        feedback(args.source,args.output,studies[args.study])
