"""Generate the tables and the complete per-origin effect vectors with NumPy."""
import argparse
import csv
from pathlib import Path
import numpy as np
if __package__:
    from . import absence, components, establish, panel, order, recovery, spacing
else:
    import absence
    import components
    import establish
    import panel
    import order
    import recovery
    import spacing


def write(path, records):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def ratio(num, den):
    return float(num / den) if den else ""


def row(arm, v):
    alive = v["alive"]
    return dict(arm=arm, origins=len(alive), survived=int(sum(alive>0)),
                at_capacity=int(sum(alive==512)), mean_alive=alive.mean(),
                mean_births=v["births"].mean(), mean_breeders=v["breeders"].mean(),
                mean_net=(v["earned"]-v["lost"]).mean(), decisions=v["decisions"].sum(),
                spoiled=ratio(v["bad"].sum(),(v["good"]+v["bad"]).sum()),
                **{"gather_"+k:ratio(v["g"+k].sum(), v[k].sum()) for k in ("gg","gb","bg","bb")})


def grid(arm, v):
    return dict(arm=arm, origins=len(v["alive"]), majority=v["majority"].sum(),
                origins_with_majority_agent=int(sum(v["majority"]>0)),
                **{k:v[k].mean()/panel.DEN for k in panel.HEADER[28:] if k != "majority"})


def export(path, data, effects):
    first = next(iter(data.values()))
    write(path/"origins.csv", [
        dict(seed=seed, host=first["host"][i], a=first["a"][i], b=first["b"][i],
             **{k:x[i] for k,x in effects.items()}) for i,seed in enumerate(first["seed"])])
    write(path/"directions.csv", [
        dict(a=a,b=b,**{k:x[(first["a"]==a)&(first["b"]==b)].mean() for k,x in effects.items()})
        for a,b in [(1,1),(-1,1),(1,-1),(-1,-1)]])
    write(path/"arms.csv",[row(k,v) for k,v in data.items() if not k.endswith("probe")])
    probes = [grid(k,v) for k,v in data.items() if k.endswith("probe")]
    if probes:
        write(path/"probes.csv",probes)


def paired(path,out,parts=None):
    data = panel.load(path)
    export(out,data,panel.effects(data))
    keep = data["hard"]["alive"]>0
    write(out/"available.csv",[
        row(k,{label:x[keep] for label,x in data[k].items()})
        for k in ("early_a","late_a","alone_a","intact","late_b")])
    write(out/"tradeoffs.csv",[
        dict(seed=seed,available=int(keep[i]),
             **{arm+"_"+metric:data[arm][metric][i] for arm in
             ("early_a","late_a","alone_a","late_b","intact","both_transfer")
             for metric in ("alive","breeders","earned","lost")})
        for i,seed in enumerate(data["intact"]["seed"])])
    if parts is None:
        return
    with parts.open() as f:
        reader = csv.reader(f)
        if next(reader)!=components.HEADER:
            raise ValueError("unexpected components header")
        rows = list(reader)
    m = len(components.ORDER)
    if len(rows) != m*panel.N:
        raise ValueError("component panel incomplete")
    for i in range(panel.N):
        components.check(rows[i*m:(i+1)*m],i,data,False)
    write(out/"components.csv",[
        row(k,{name:np.array([int(r[j]) for r in rows[i::m]])
               for j,name in enumerate(components.HEADER) if j>=5})
        for i,k in enumerate(components.ORDER)])


def withdrawal(path,out,study=absence):
    d = study.load(path)
    export(out,{"_".join(k):v for k,v in d.items()},study.effects(d))
    records = []
    for mode in study.MODES:
        before = d["shared","before"]["alive"]>0
        source = d[mode,"t6144"]["alive"]>0
        success = d[mode,"transfer"]["alive"]>0
        back = d[mode,"return"]["alive"]>0
        records.append(dict(path=mode, start=sum(before), donor=sum(source),
                            transfer=sum(success), original=sum(back),
                            both=sum(success & back), transfer_only=sum(success & ~back),
                            original_only=sum(back & ~success), lost_before_test=sum(before & ~source),
                            failed_with_living_donor=sum(source & ~success)))
    write(out/"retention.csv",records)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--components",type=Path)
    group.add_argument("--absence",action="store_true")
    group.add_argument("--spacing",action="store_true")
    group.add_argument("--order",action="store_true")
    group.add_argument("--establish",action="store_true")
    group.add_argument("--recovery",action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.absence or args.spacing:
        withdrawal(args.input,args.output,spacing if args.spacing else absence)
    elif args.establish:
        d=establish.load(args.input)
        export(args.output,{str(a)+"_"+k:v for (a,k),v in d.items()},establish.effects(d))
    elif args.recovery:
        d=recovery.load(args.input)
        export(args.output,{"_".join(k):v for k,v in d.items()},recovery.effects(d))
    elif args.order:
        d=order.load(args.input)
        export(args.output,{"_".join(k):v for k,v in d.items()},order.effects(d))
    else:
        paired(args.input,args.output,args.components)
