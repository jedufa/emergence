"""Audit the prospective founding CSV and reconstruct its paired intervals."""
import argparse
import csv
from math import floor, isclose
from pathlib import Path

import numpy as np

CONFIG = {
    # Eligibility, cutoff, original reserves reduced, source risk
    "standard": (31,32,0,224),
    "strict": (60,32,0,224),
    "adjusted": (60,64,0,224),
    "policy": (31,64,0,224),
    "strict30": (60,32,1,224),
    "adjusted30": (60,64,1,224),
    "mild": (60,64,0,128),
    "mild30": (60,64,1,128),
}
HOSTS = "intact last drop ongoing repeat".split()
STAGES = list("123456") + [arm+suffix for arm in HOSTS for suffix in ("_start","")]
EFFECTS = ("original_cost first_payment time_gained residual_cost moderate exposure "
           "frozen earlier continuing duplicate").split()


def read(path):
    cases = []
    with path.open() as f:
        reader = csv.DictReader(f)
        for i in range(96):
            seed, host = 1260000011+2111*i, 1270000031+2179*i
            case = {}
            for name, settings in CONFIG.items():
                threshold, cutoff, low, risk = settings
                for stage in STAGES:
                    raw = next(reader, None)
                    if not raw or raw.pop("path") != name or raw.pop("stage") != stage:
                        raise ValueError(f"{i} bad treatment or missing row")
                    x = {k:int(v) for k,v in raw.items()}
                    case[name,stage] = x
                    source = stage.isdigit()
                    start = stage == "1" or stage.endswith("_start")
                    if start:
                        previous = 256
                    end = 2400 if source else 1800 if start else 5400
                    if ([x[k] for k in ("seed","host","threshold","cutoff","low","risk",
                                        "mu","length","frozen","slope")] !=
                            [seed,host,threshold,cutoff,low,risk if source else 384,8,8,0,32]):
                        raise ValueError(f"{i} altered inputs")
                    check_record(x, previous, 256 if start else 0, end, threshold if source else 60)
                    if not source and not stage.startswith(("ongoing", "repeat")) and x["mutations"]:
                        raise ValueError("unexpected host mutation")
                    if not source and not case[name,"6"]["alive"]:
                        # Frozen blank replacements have neither inherited nor new circuits.
                        if stage.startswith(("last","drop")):
                            key = "intact_start" if start else "intact"
                            if x != case[name,key]:
                                raise ValueError("blank host controls diverged")
                    previous = x["alive"]
            cases.append(case)
        if next(reader, None):
            raise ValueError("extra observations")
    return cases


def check_record(r, previous, founders, length, threshold):
    d,b,n,t = (r[k] for k in ("decisions","births","alive","ticks"))
    if (r["founders"] != founders or not 0 <= t <= length or n and t != length
            or bool(t) != bool(previous) or not 0 <= n <= min(512,previous+b)
            or not t <= d <= 512*t or 2*b > d or r["mutations"] > 72*b
            or (t < 384 and r["alive384"]) or (t < 1024 and r["alive1024"])):
        raise ValueError("impossible demographic history")
    if (r["good"]+r["bad"] > r["gathers"] or r["gathers"] > d
            or not r["good"] <= r["earned"] <= 7*r["good"]
            or not r["bad"] <= r["lost"] <= 7*r["bad"]
            or sum(r["prev_"+x] for x in ("neg","zero","pos")) != d
            or sum(r["after_"+x] for x in ("neg","zero","pos")) != r["gathers"]):
        raise ValueError("invalid harvest or feedback")
    first = r["breeders"]
    if (first+r["repeat"]+r["prior"]+r["founder_first"] != 2*b
            or not 0 <= r["founder_first"] <= founders
            or not 0 <= r["first_direct"] <= first <= r["paired"] <= r["ready"] <= r["reached"] <= b
            or not r["first_direct"] <= r["paired_direct"] <= r["ready_direct"]
            <= r["reached_direct"] <= r["direct"] <= b
            or (not founders and r["direct"]) or (founders and r["prior"])):
        raise ValueError("invalid parent classifications")
    if (r["full"] > first or threshold==60 and r["full"] != first
            or not first <= r["age"] <= 511*first
            or not r["least"]*first <= r["gain"] <= r["most"]*first
            or first and r["least"] < threshold-30
            or r["exact"] and r["least"] != threshold-30
            or r["low"] and length==2400 and r["founder_gain"] < (threshold-30)*r["founder_first"]):
        raise ValueError("eligibility or first payment mismatch")


def differences(x):
    def alive(path):
        return int(x[path,"6"]["alive"] > 0)

    def transfer(path,arm="intact"):
        return alive(path) if x[path,arm]["alive"] else 0

    def first(path):
        row=x[path,"1"]
        return row["first_direct"]/row["direct"] if row["direct"] else 0

    def gain(arm,*tests):
        if not alive("mild30"):
            return 0
        return min(x["mild30",arm]["breeders"]-x["mild30",k]["breeders"] for k in tests)

    return (alive("standard")-alive("strict"), first("adjusted")-first("strict"),
            sum(x["adjusted",k]["ticks"]-x["strict",k]["ticks"] for k in "123456"),
            alive("policy")-alive("adjusted"), transfer("adjusted")-.5,
            transfer("mild30")-transfer("adjusted30"), transfer("mild30")-.5,
            gain("intact","last","drop"), transfer("mild30","ongoing")-.5,
            gain("ongoing","repeat"))


def audit(cases, effects):
    with effects.open() as f:
        rows=list(csv.DictReader(f))
    if [r["name"] for r in rows] != EFFECTS:
        raise ValueError("effect order")
    n=len(cases)
    values=np.asarray([differences(case) for case in cases])
    indices=np.random.default_rng(126771).integers(n,size=(20000,n))
    weights=np.array([np.bincount(sample,minlength=n) for sample in indices])
    draws=np.sort((weights@values)/n,axis=0)
    for x,samples,row in zip(values.T,draws.T,rows):
        def quantile(p):
            k=(len(samples)-1)*p
            i=floor(k)
            return samples[i]+(k-i)*(samples[i+1]-samples[i])
        expected=dict(n=n,mean=sum(x)/n,wins=sum(x>0),ties=sum(x==0),losses=sum(x<0),
                      lower95=quantile(.025),upper95=quantile(.975),positive=int(quantile(.0025)>0),
                      lower_family=quantile(.0025),upper_family=quantile(.9975))
        for key, value in expected.items():
            if not isclose(value,float(row[key]),abs_tol=1e-10,rel_tol=1e-12):
                raise ValueError(f"{row['name']} {key} mismatch")


def summary(cases):
    for path in CONFIG:
        for stage in STAGES:
            rows=[c[path,stage] for c in cases]
            selected=[r for c,r in zip(cases,rows) if c[path,"6"]["alive"]]
            attempts=rows if stage.isdigit() else selected
            positive=[r for r in rows if r["breeders"]]
            counts={k:sum(r[k] for r in rows) for k in (
                "alive","ticks","founder_first","founder_gain","direct","reached_direct",
                "ready_direct","paired_direct","first_direct","gap","gathers_gap","rest_gap",
                "births","reached","ready","paired","breeders","prior","repeat","gain","full",
                "exact","age","mutations","decisions","gathers","good","bad","earned","lost")}
            yield dict(path=path,stage=stage,n=len(rows),
                       alive384=sum(r["alive384"]>0 for r in rows),
                       alive1024=sum(r["alive1024"]>0 for r in rows),
                       alive_end=sum(r["alive"]>0 for r in rows),
                       qualified=sum(r["alive"]>0 for r in attempts),
                       full_capacity=sum(r["alive"]==512 for r in attempts),
                       donor_breeders=sum(r["breeders"] for r in attempts),
                       smallest_gain=min((r["least"] for r in positive),default=None),
                       largest_gain=max((r["most"] for r in positive),default=None),
                       largest_direct=max(r["max_direct"] for r in rows), **counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases",type=Path)
    p.add_argument("effects",type=Path)
    p.add_argument("summary",type=Path)
    args=p.parse_args()
    cases=read(args.cases)
    audit(cases,args.effects)
    rows=list(summary(cases))
    with args.summary.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Checked {len(cases)*len(rows)} stage rows and {len(EFFECTS)} paired effects.")
