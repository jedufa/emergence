"""Independent recheck of all ten contrasts and origin-level summaries."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np


def read(path,development=False):
    first=1050000013 if development else 1340000011
    second=1060000019 if development else 1350000031
    cases={(first+2111*i,second+2179*i):{} for i in range(4 if development else 96)}
    expected={(i,"source") for i in range(1,25)}
    for k in [6,24]:
        arms=["intact","ongoing"]
        if k==24:
            arms+=["same","cut","drop","keep","same_on","cut_on","drop_on","reserve"]
        expected.update((k,name+suffix) for name in arms for suffix in ["","_start"])
    with path.open() as f:
        for record in csv.DictReader(f):
            stage=record.pop("stage")
            x={k:int(v) for k,v in record.items()}
            key=x["seed"],x["host"]
            index=x["phase"],stage
            if (key not in cases or index in cases[key] or index not in expected
                    or x["model"] or x["cycles"] or x["risk"]!=144 or x["units"]!=2):
                raise ValueError("unexpected record")
            cases[key][index]=x
    for series in cases.values():
        if series.keys()!=expected:
            raise ValueError("incomplete case")
        for (k,name),v in series.items():
            src=name=="source"
            start=name.endswith("_start")
            if src:
                before=256 if k==1 else series[k-1,"source"]["alive"]
            elif start:
                before=256 if series[k,"source"]["alive"] else 0
            else:
                before=series[k,name+"_start"]["alive"]
            new=start or (src and k==1)
            n,b,a=v["breeders"],v["births"],v["alive"]
            if (v["founders"]!=(before if new else 0)
                    or n!=v["first"] or n!=v["full"] or not 0<=n<=b
                    or b*2!=n+v["repeat"]+v["prior"]+v["founder_first"]
                    or (n>0 and v["least"]<30)
                    or v["gain"]<v["least"]*n or v["gain"]>v["most"]*n
                    or name!="reserve_start" and v["founder_gain"]<30*v["founder_first"]
                    or (not before and (v["ticks"] or b or a or v["decisions"]))
                    or v["decisions"]-v["steady"]-v["changed"]!=before+b-a
                    or v["matched"]!=sum(v[j] for j in ("prefer","avoid","absent","stable"))
                    or (name.startswith("cut") and (v["prefer"] or v["avoid"]))
                    or not 0<=v["varied"]<=v["compares"]<=v["connected"]<=a):
                raise ValueError(f"inconsistent records at {k} {name}")
        verify_sign_controls(series)
    return list(cases.values())


def verify_sign_controls(series):
    # With positive raw levels, same-sign sums and pure delays have a
    # constant sign. Duplicating the older level in such channels never
    # changes a score once two readings exist. Magnitudes can still differ.
    diagnostics=set(("checked pairs visible up down both neither altered "
                     "matched prefer avoid stable absent coded inexact").split())
    for suffix in ("_start",""):
        for left,right in (("intact","keep"),("same","drop"),("same_on","drop_on")):
            a,b=(series[24,arm+suffix] for arm in (left,right))
            if any(a[k]!=b[k] for k in a.keys()-diagnostics):
                raise ValueError(f"{left} and {right} differ beyond scoring diagnostics")


def differences(series):
    def late(name):
        return series[24,name]["breeders"]
    def survival(name,k=24):
        return int(series[k,name]["alive"]>0)
    ongoing=survival("ongoing")
    frozen=survival("intact")
    baseline=max(late("same"),late("cut"))
    intact=series[24,"intact"]
    return {
        "ongoing":ongoing-.5,
        "ongoing_memory":late("ongoing")-max(late("cut_on"),late("same_on")),
        "ongoing_delta":late("ongoing")-late("drop_on"),
        "frozen":frozen-.5,
        "frozen_memory":late("intact")-baseline,
        "frozen_delta":late("intact")-late("drop"),
        "isolated":late("keep")-baseline,
        "choice":((intact["prefer"]-intact["avoid"])/intact["matched"]
                  if intact["matched"] else 0),
        "longer":ongoing-survival("ongoing",6),
        "frozen_longer":frozen-survival("intact",6),
    }


def audit(cases,path):
    raw=[differences(series) for series in cases]
    with path.open() as f:
        table=list(csv.DictReader(f))
    if [r["name"] for r in table]!=list(raw[0]):
        raise ValueError("wrong endpoint family")
    n=len(cases)
    indices=np.random.default_rng(134771).integers(n,size=(20000,n))
    for row in table:
        score=np.array([r[row["name"]] for r in raw])
        draws=np.mean(score[indices],axis=1)
        low,high,lo,hi=np.percentile(draws,[2.5,97.5,.25,99.75])
        values=dict(n=n,mean=score.mean(),lower95=low,upper95=high,
                    lower_family=lo,upper_family=hi,wins=(score>0).sum(),
                    ties=(score==0).sum(),losses=(score<0).sum(),positive=int(lo>0))
        for name,value in values.items():
            if abs(float(row[name])-value)>1.e-9 or not np.isfinite(float(row[name])):
                raise ValueError(f"{row['name']} {name} mismatch")


def summarize(cases):
    # Stage sums are descriptive. All inferential contrasts weight origins equally.
    for k,name in cases[0]:
        rows=[s[k,name] for s in cases]
        event=lambda key:sum(v[key]>0 for v in rows)
        total=lambda key:sum(v[key] for v in rows)
        result=dict(phase=k,stage=name,live_origins=event("alive"),
                    breeding_origins=event("breeders"),probe_origins=event("matched"),
                    comparator_origins=event("compares"),
                    majority_comparator=sum(v["compares"]*2>v["alive"] for v in rows),
                    median_fraction=np.median([v["compares"]/max(v["alive"],1) for v in rows]),
                    least=min((v["least"] for v in rows if v["breeders"]),default=0),
                    most=max(v["most"] for v in rows))
        for key in ("alive","births","breeders","mutations","founders","founder_first",
                    "founder_gain","direct","first_direct","full","exact","gain","age",
                    "connected","compares","varied","decisions","gathers","checked",
                    "matched","prefer","avoid","stable","absent","coded","inexact"):
            result[key]=total(key)
        yield result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("effects",type=Path,nargs="?")
    p.add_argument("--development",action="store_true")
    args=p.parse_args()
    cases=read(args.raw,args.development)
    if not args.development:
        if not args.effects:
            p.error("effects file required for confirmation")
        audit(cases,args.effects)
    rows=list(summarize(cases))
    writer=csv.DictWriter(sys.stdout,list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
