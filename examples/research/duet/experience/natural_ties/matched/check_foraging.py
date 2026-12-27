"""Reassemble the passive harvest audit from matched-study control decisions."""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.natural_ties.matched import foraging as fg, verify as v

DATA=HERE/"foraging"
GROUPS=fg.GROUPS
METRICS=fg.METRICS
require=v.require


def expected_rows():
    assignments=fg.run.assign()
    for path in sorted(v.DATA.glob("windows_*.csv")):
        for raw in fg.run.base.read(path):
            seed=int(raw["seed"])
            if int(raw["field"]) in assignments[seed] and raw["arm"]=="0":
                yield {k:int(x) for k,x in raw.items()}


def totals(rows):
    return {k:sum(r[k] for r in rows) for k in METRICS}


def check_counts(r):
    require(all(r[k]>=0 for k in METRICS if k not in ("actual","opposite")) and
            r["to_food"]<=r["rest"] and r["to_rest"]<=r["food"] and
            r["rest"]+r["food"]<=r["probes"] and
            r["to_food"]+r["to_rest"]<=r["actions"]<=r["different"]<=r["probes"],
            "opportunity or action count")
    require(r["good"]+r["bad"]+r["zero"]==r["to_rest"] and
            r["good"]-7*r["bad"]<=r["actual"]<=7*r["good"]-r["bad"] and
            abs(r["opposite"])<=7*(r["good"]+r["bad"]) and
            (r["actual"]-r["opposite"])%2==0,"signed harvest")


def breakdown(records):
    rows=[]
    fields=fg.run.assign()
    for r,control in zip(records,expected_rows(),strict=True):
        seed,key,part=(r[k] for k in ("seed","field","part"))
        require((seed,key,part)==(control["seed"],control["field"],control["part"]) and
                key in fields[seed],"misassigned probe")
        n=(control["ticks"]+2)//5
        require(n<=r["sampled"]<=min(control["decisions"],n*512),"sample size")
        require(sum(r[g+"_probes"] for g in GROUPS)<=r["sampled"],"excess eligible probes")
        for group in GROUPS:
            item={k:r[group+"_"+k] for k in METRICS}
            check_counts(item)
            if group in ("gain","loss"):
                require(item["different"]==item["probes"],"previous value did not differ")
            rows.append(dict(seed=seed,field=key,part=part,group=group,**item))
    require(len(rows)==57*4*4,"window coverage")
    return rows


def combine(rows):
    summary=[]
    for group in GROUPS:
        current=totals([r for r in rows if r["group"]==group])
        current.update(net=current["actual"]-current["to_rest"],
                       opposite_net=current["opposite"]-current["to_rest"])
        summary.append(dict(group=group,**current))
    origins=[]
    for seed in fg.run.assign():
        within=[r for r in rows if r["seed"]==seed]
        gain=totals([r for r in within if r["group"]=="gain"])
        tied=totals([r for r in within if r["group"]!="unequal"])
        n=gain["to_rest"]
        origins.append(dict(seed=seed,tied_to_rest=tied["to_rest"],gain_to_rest=n,
                            other_to_rest=tied["to_rest"]-n,actual=gain["actual"],opposite=gain["opposite"],
                            gain_share=Fraction(n,tied["to_rest"]) if tied["to_rest"] else None))
    tests=[]
    for a,b in (("gain_to_rest","other_to_rest"),("actual","opposite")):
        d=[r[a]-r[b] for r in origins]
        raw=v.sign(d)
        # Within this separate two-test family the adjustment factor is two.
        raw["adjusted"]=min(1,2*raw["p"])
        raw["passed"]=int(raw["wins"]>raw["losses"] and raw["adjusted"]<Fraction(1,20))
        tests.append(dict(first=a,second=b,**raw))
    return summary,origins,tests


def analyze(folder):
    observations=(folder/"foraging.csv").read_bytes()
    with (folder/"foraging.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader)==fg.COLUMNS,"measurement columns")
        records=[dict(zip(fg.COLUMNS,map(int,r),strict=True)) for r in reader]
    require(v.render(records)==observations,"uncanonical passive observation")
    summary,origins,tests=combine(breakdown(records))
    tables={"foraging.csv":observations,"summary.csv":v.render(summary),
            "origins.csv":v.render(origins),"tests.csv":v.render(tests)}
    receipt=dict(fields=57,windows=len(records),sampled=sum(r["sampled"] for r in records),
                 plan_sha256=sha256((HERE/"FORAGING_PLAN.md").read_bytes()).hexdigest(),
                 files={k:sha256(t).hexdigest() for k,t in tables.items()})
    tables["records.json"]=(json.dumps(receipt,indent=2)+"\n").encode()
    return tables


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    if args.write and not args.raw:
        cli.error("--write requires --raw")
    v.parent.f.compare(v.tables(v.DATA),v.DATA,False)
    if args.raw:
        blob=(",".join(fg.COLUMNS)+"\n").encode()
        for seed in fg.run.assign():
            blob+=zlib.decompress((args.raw/f"{seed}.sequence.z").read_bytes())
        require(blob==(args.raw/"foraging.csv").read_bytes(),"sidecar mismatch")
    tables=analyze(args.raw or args.data)
    v.parent.f.compare(tables,args.data,args.write)
    print("Verified tied decisions and harvests on all 57 unmodified controls.")
    print(tables["tests.csv"].decode(),end="")


if __name__=="__main__":
    main()
