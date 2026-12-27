"""Keep the action counts fixed on each challenge decision, permute the recipients."""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin_link import run, other, cohort
from examples.research.duet.experience.opening import long_analysis
from examples.research.duet.experience.origin_link.trace import SEED,require,write

SEEDS=(SEED,*other.OTHERS)
FIELDS=[4260000011+11789*i for i in range(6)]
BINS="seed field shuffled size decisions aligned pairable groups mixed gathers changed bad_before bad_after before after available numerator".split()
HEADER=["field","shuffled",*run.follow.HEADER[1:]]


def customize(cu,level,opening,alt):
    run.customize(cu,level,opening,alt)
    long=opening/"long.cpp"
    src=long.read_text()
    src=run.r.replace(long,src,"        if constexpr (requires { w.keep; }) test.keep=w.keep;","")
    src=run.r.replace(long,src,"    } else test.inspect=true;",
                      "    } else test.inspect=!allocation::study.shuffle;")
    long.write_text(src)
    src=cu.read_text()
    anchor="__global__ void advance_reference_kernel("
    src=run.r.replace(cu,src,anchor,(run.HERE/"exchange.hpp").read_text()+"\n"+anchor)
    anchor="            slot_plan[slot] = (action << 16) | static_cast<int>(target);\n        }"
    src=run.r.replace(cu,src,anchor,anchor+"""
        distribute(row,slot_plan,actions_taken,adjustments,spoiled,capability_mask,tick_rng_key);""")
    cu.write_text(src)


def launch(root):
    root.mkdir(parents=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        exe=run.r.build(tmp,source=run.HERE/"assignment.cpp",customize=customize)
        with (root/"bins.csv").open("x",newline="") as out:
            csv.writer(out,lineterminator="\n").writerow(BINS)
        with (root/"panel.csv").open("x",newline="") as out,(root/"prefix.csv").open("x") as prefixes:
            csv.writer(out,lineterminator="\n").writerow(HEADER)
            print("seed,prefix",file=prefixes)
            out.flush()
            for s in SEEDS:
                subprocess.run([exe,tmp/"prefix",root/"bins.csv"],input=f"{s}\n",
                               text=True,stdout=out,check=True)
                print(s,sha256((tmp/"prefix").read_bytes()).hexdigest(),sep=",",file=prefixes,flush=True)
                print(s,round(time.monotonic()-start,1),flush=True)


def validate_bins(data,treatment):
    require(data and data[0]["size"]==0 and
            [r["size"] for r in data]==sorted({r["size"] for r in data}),"missing or repeated group size")
    initial=data[0]
    for r in data:
        n=r["size"]
        require(tuple(r[k] for k in ("seed","field","shuffled"))==treatment and
            all(r[k]==initial[k] for k in ("decisions","aligned","pairable")),"key or decision total")
        require(0<=n<=512 and 0<=r["mixed"]<=r["groups"] and
                0<=r["changed"]<=n*r["mixed"] and r["changed"]%2==0 and
                r["gathers"]<=r["groups"]*n and 0<=r["available"]<=7*r["gathers"]
                and abs(r["numerator"])<=n*r["available"],"group accounting")
        require(n or all(not r[k] for k in BINS[7:]),"nonempty sentinel")
        for stage in ("before","after"):
            require(abs(r[stage])<=r["available"] and
                    2*r["bad_"+stage]<=r["available"]-r[stage]<=14*r["bad_"+stage] and
                    (r["available"]-r[stage])%2==0 and r["bad_"+stage]<=r["gathers"],
                    "impossible harvest")
        require(treatment[-1] or (not r["changed"] and r["before"]==r["after"]
                and r["bad_before"]==r["bad_after"]),"intact application")
        require(r["changed"] or (r["before"]==r["after"] and
                r["bad_before"]==r["bad_after"]),"change without reassignment")
    values={k:initial[k] for k in BINS[4:7]}
    values.update({k:sum(r[k] for r in data) for k in BINS[7:-1]})
    require(sum(r["size"]*r["groups"] for r in data)==values["pairable"]<=values["aligned"]
            <=values["decisions"] and values["changed"]<=2*values["gathers"],"participant count")
    mean=sum((Fraction(r["numerator"],r["size"]) for r in data[1:]),Fraction())
    return dict(**values,expected=mean,excess=values["before"]-mean,
                per_gather=(values["before"]-mean)/values["gathers"] if values["gathers"] else None)


def analyze(panel,root,out,*,sources=None,seeds=SEEDS,fields=FIELDS,labels=BINS):
    expected=cohort.inputs(panel) if sources is None else sources
    with (root/"prefix.csv").open(newline="") as src:
        require(list(csv.reader(src))==[["seed","prefix"],*[[str(s),expected[s,"S2400"][2][0][0]]
                for s in seeds]],"changed source prefix")
    groups={}
    with (root/"bins.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==labels,"bin labels")
        for raw in reader:
            r=dict(zip(BINS,map(int,raw),strict=True))
            groups.setdefault((r["seed"],r["field"],r["shuffled"]),[]).append(r)
    results=[]
    pairs=[]
    with (root/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==HEADER,"unexpected matched panel")
        for seed in seeds:
            original=expected[seed,"S2400"][2]
            require([next(reader,None) for _ in range(24)]==
                    [[str(seed),"-1",*r[1:]] for r in original[:24]],"mild history mismatch")
            for field in [seed,*fields]:
                episodes=[]
                for arm in (0,1):
                    block=[next(reader,[]) for _ in range(4)]
                    require(all(r[:2]==[str(field),str(arm)] for r in block),"changed comparison")
                    branch=[[original[0][0],*r[2:]] for r in block]
                    if not arm and seed==field:
                        require(original[24:]==branch,"changed intact field")
                    tab=long_analysis.validate(seed,"S2400",original[:24]+branch,solo=True)
                    r=validate_bins(groups.pop((seed,field,arm)),(seed,field,arm))
                    def total(k):
                        return sum(tab["hard",i][k] for i in range(1,5))
                    last=tab["hard",4]
                    require(r["decisions"]==total("decisions") and r["bad_after"]<=total("bad")
                            and r["gathers"]<=total("gathers") and (not arm or not total("checks")),
                            "incompatible challenge")
                    episodes.append(dict(seed=seed,field=field,original=int(seed==field),shuffled=arm,
                        alive=int(last["active"]>0),end=last["active"],last=last["start"]+last["ticks"],
                        births=total("births"),deaths=total("births")+tab["source",24]["active"]-last["active"],
                        net=total("earned")-total("lost"),**r))
                a,b=episodes
                if not b["changed"]:
                    require(dict(b,shuffled=0)==a,"inert manipulation changed outcomes")
                results.extend(episodes)
                pairs.append(dict(seed=seed,field=field,original=a["original"],intact=a["alive"],
                    shuffled=b["alive"],end=a["end"],other=b["end"],sensitive=a["pairable"],
                    switched=b["changed"],actual=a["before"],expected=a["expected"],excess=a["excess"],
                    per_gather=a["per_gather"]))
        require(not groups and next(reader,None) is None,"trailing comparison")
    out.mkdir(parents=True)
    write(out/"groups.csv",results)
    write(out/"pairs.csv",pairs)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    launch(args.out)
    analyze(args.panel,args.out,args.out/"res")
