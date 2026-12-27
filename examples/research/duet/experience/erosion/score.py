"""Paired factorial screen and descriptive censuses for an erosion replay."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np

if __package__:
    from . import run
else:
    import run


def survival(record):
    return int(record["alive"] > 0)


def factorial(y):
    """Average main effects, unscaled difference of differences."""
    n, a, b, both = (np.asarray(y[arm],dtype=float) for arm in run.ARMS)
    return dict(native=((a-n)+(both-b))/2, circuit=((b-n)+(both-a))/2,
                interaction=(both-b)-(a-n))


def effects(windows, assays):
    values = {}
    endpoints = {
        "survival": lambda w,a,r: survival(w[r,36000]),
        "lifetime": lambda w,a,r: w[r,36000]["clock"],
        "breeders": lambda w,a,r: w[r,36000]["breeders"],
        "transfer": lambda w,a,r: survival(a[r,7200,"own"]),
    }
    for endpoint, function in endpoints.items():
        by_arm = {r: [function(w,a,r) for w,a in zip(windows,assays)] for r in run.ARMS}
        for name, effect in factorial(by_arm).items():
            values[endpoint+"_"+name] = effect
    for r in run.ARMS:
        values["dependence_"+r] = np.array([
            a[r,7200,"own"]["breeders"]-a[r,7200,"flat"]["breeders"] for a in assays])
    for r in run.ARMS[1:]:
        values["pause_"+r] = np.array([
            survival(a[r,1800,"pause"])-survival(w[r,7200]) for w,a in zip(windows,assays)])
    assert len(values)==19
    return values


def average(values):
    data = list(values)
    return mean(data) if data else ""


def ratio(rows, metric, denominator):
    return average(metric(x)/x[denominator] for x in rows if x[denominator])


def summarize(rows):
    live = [r for r in rows if r["alive"]]
    result = dict(n=len(rows),start=sum(x["start_alive"]>0 for x in rows),alive=len(live),
                  capacity=sum(x["alive"]==512 for x in rows),
                  population=average(x["alive"] for x in rows),
                  survivor_population=average(x["alive"] for x in live))
    for k in ("births","breeders","mutations","native","gathers","bad","earned","lost","clock"):
        result[k]=average(x[k] for x in rows)
    result["net"]=average(x["earned"]-x["lost"] for x in rows)
    result["net_per_action"]=ratio(rows,lambda x:x["earned"]-x["lost"],"decisions")
    result["live_tested"]=sum(x["paired"]>0 for x in rows)
    result["live_response"]=ratio(rows,lambda x:x["up"]-x["down"],"paired")
    result["probe_response"]=ratio(rows,lambda x:(x["probe_up"]-x["probe_down"])/40,"alive")
    result["newborn_tested"]=sum(x["sampled"]>0 for x in rows)
    result["newborn_change"]=ratio(rows,lambda x:(x["after"]-x["before"])/40,"sampled")
    for k in ("improved","impaired","opposed_gain","opposed_loss","uptake_up","uptake_down"):
        result["newborn_"+k]=ratio(rows,lambda x:x[k],"sampled")
    for k in run.CENSUS:
        if k not in ("probe_up","probe_down","stock","waste","impact"):
            result[k]=ratio(rows,lambda x:x[k],"alive")
    for k in ("stock","waste","impact"):
        result[k]=average(x[k]/1024 for x in live)
    return result


def trajectories(windows):
    for arm,stop in windows[0]:
        yield dict(arm=arm,stop=stop,**summarize([w[arm,stop] for w in windows]))


def transfers(windows,assays):
    for arm,stop,mode in assays[0]:
        if mode!="own":
            continue
        donor = [a for a in assays if a[arm,stop,mode]["available"]]
        result = dict(arm=arm,stop=stop,n=len(assays),available=len(donor))
        for m in ("own","flat"):
            result[m+"_survival"]=sum(survival(a[arm,stop,m]) for a in assays)
            result[m+"_breeders"]=average(a[arm,stop,m]["breeders"] for a in assays)
        result["both_alive"]=sum(survival(a[arm,stop,"own"])*survival(a[arm,stop,"flat"]) for a in assays)
        yield result


def forks(windows, assays):
    # Condition only for diagnosis. Preserve non-survivors in primary endpoints.
    for arm in run.ARMS:
        for t,follow in run.FOLLOW.items():
            for lived in (0,1):
                indices = [i for i,w in enumerate(windows)
                           if survival(w[arm,t]) and survival(w[arm,follow])==lived]
                rows = [windows[i][arm,t] for i in indices]
                a = [assays[i] for i in indices]
                result = dict(arm=arm,stop=t,follow=follow,future_alive=lived,
                              pause=sum(survival(x[arm,t,"pause"]) for x in a),
                              fresh=sum(survival(x[arm,t,"own"]) for x in a),
                              both_survive=sum(survival(x[arm,t,"pause"])*survival(x[arm,t,"own"])
                                               for x in a))
                yield dict(**result,**summarize(rows))


def write(path, rows):
    data = list(rows)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def score(root, reference=None):
    pilot=reference is None
    windows, assays = run.read(root,pilot,None if pilot else run.reference(reference))
    write(root/"trajectories.csv",trajectories(windows))
    write(root/"transfers.csv",transfers(windows,assays))
    write(root/"forks.csv",forks(windows,assays))
    if not pilot:
        results = run.moderate.confirm.panel.summarize(effects(windows,assays),seed=124177,draws=20000)
        write(root/"effects.csv", results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot",action="store_true")
    group.add_argument("--reference",type=Path)
    args=p.parse_args()
    score(args.root,args.reference)
