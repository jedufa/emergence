"""Reconcile memory transmission dose, sampled action changes and paired outcomes."""
from collections import defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.linkage import run
from examples.research.duet.experience.upkeep.analyze import exact, require

METRICS=("survival","ticks","births")
PAIRS=(("whole","rows"),("block","rows"))
TOTALS="ticks births breeders decisions paid exposure third_paths checks checked_copies".split()+run.DOSE


def prior():
    windows=defaultdict(list)
    for path in sorted(run.PRIOR.glob("entered_*.csv")):
        for v in run.read(path):
            if v["phase"]=="frozen":
                windows[int(v["seed"])].append(v)
    endpoints={int(v["seed"]):v for v in run.read(run.PRIOR/"states.csv") if v["phase"]=="frozen"}
    sources={int(v["seed"]):int(v["at57600"]) for v in run.read(run.PRIOR/"origins.csv")}
    require(sum(map(len,windows.values()))==280 and len(endpoints)==12 and
            list(windows)==[k for k in sources if sources[k]],"earlier sample")
    return windows,endpoints,sources


def window(v,old,arm):
    require(min(v.values())>=0,"negative count")
    born,ticks,active,d=v["births"],v["ticks"],v["active"],v["decisions"]
    require(old and 0<ticks<=3600 and (ticks==3600 or not active) and active<=min(512,old+born)
            and ticks<=d<=512*ticks and v["breeders"]<=born<=d//2
            and v["good"]+v["bad"]<=v["gathers"]<=d and v["risk"]<=d,"demography")
    require(v["paid"]<=min(d,v["exposure"]) and v["exposure"]<=6*d and v["max_birth"]<=6
            and v["third_paths"]<=born and v["deep"]<=v["wide"]<=active
            and v["oldest"]<=v["largest"]<=6 and v["power"]<=6*active
            and v["power"]<=v["copied"]<=2*v["power"],"width or payment")
    require(not any(v[k] for k in ("additions","deletions","up_attempts","down_attempts",
                                    "point_changes","altered","masked")),"new mutation or restriction")
    require(v["checked_copies"]==2*born and 2*v["joint"]<=v["eligible"]<=10*born
            and v["joint"]<=2*born and v["changed"]<=v["switched"]<=v["eligible"]
            and v["mosaics"]<=v["copies"]<=min(2*born,v["changed"]) and v["changed"]<=5*v["copies"]
            and v["changed"]<=v["loci"]<=20*v["changed"]
            and v["expressed"]<=min(born,v["copies"]),"transmission dose")
    require(v["food"]<=v["choices"]<=v["scores"]<=v["audited_children"]<=v["checks"]<=d
            and v["probes"]<=v["checks"] and v["favors"]+v["avoids"]+v["same"]==v["probes"]
            and v["favors"]+v["avoids"]<=v["different"]<=v["probes"]-v["weak"],"audit count")
    require((arm!="whole" or not v["switched"]) and
            (arm not in ("whole","silent") or not (v["expressed"] or v["audited_children"])),
            "changed inert control")


def same_outcome(a,b):
    keys=run.COMMON+["part","checked_copies"]
    return len(a)==len(b) and all(x[k]==y[k] for x,y in zip(a,b) for k in keys)


def check(seed,observations,frames,legacy):
    old,living,sources=legacy
    expected=run.schedule(seed)
    require([(int(v["field"]),v["arm"]) for v in frames]==expected
            and all(int(v["seed"])==seed for v in frames),"terminal schedule")
    iterator=iter(observations)
    histories={}
    out={}
    for (field,arm),boundary in zip(expected,frames,strict=True):
        branch=[]
        active=sources[seed]
        expressed=0
        for part in range(1,5):
            if not active:
                break
            row=next(iterator,None)
            require(row is not None and [row[k] for k in run.HEADER[:4]]==
                    [str(seed),str(field),arm,str(part)],"window schedule")
            v={k:int(row[k]) for k in run.HEADER[3:]}
            window(v,active,arm)
            expressed+=v["expressed"]
            require(expressed or not v["audited_children"],"probe before any changed circuit")
            branch.append(v)
            active=v["active"]
        require(all(re.fullmatch("[0-9a-f]{64}",boundary[k]) for k in ("sha256","native_sha256"))
                and (int(boundary["bytes"])>run.NATIVE_BYTES)==bool(active)
                and (active or (int(boundary["bytes"])==run.NATIVE_BYTES and
                                boundary["native_sha256"]==boundary["sha256"])),"boundary identity")
        if field==seed and arm=="whole":
            previous=[{k:int(r[k]) for k in run.COMMON+["part","checked_copies"]} for r in old[seed]]
            require(same_outcome(branch,previous),"ordinary history drift")
            require(bool(active)==(seed in living) and
                    (not active or all(boundary[k]==living[seed][k] for k in ("bytes","sha256"))),
                    "ordinary final state drift")
        if arm=="whole":
            baseline=boundary
            ordinary=branch
        else:
            if not expressed:
                require(same_outcome(ordinary,branch) and boundary["native_sha256"]==baseline["native_sha256"],
                        "native divergence without expressed change")
            if not any(r["changed"] for r in branch):
                require(boundary["sha256"]==baseline["sha256"],"divergence without physical change")
        if arm=="silent":
            require(all(x[k]==y[k] for x,y in zip(ordinary,branch,strict=True) for k in ("eligible","joint")),
                    "exposure changed under silent control")
        histories[field,arm]=branch
        out[field,arm]=dict(survival=int(bool(active)),alive=active,
                            **{k:sum(r[k] for r in branch) for k in TOTALS})
    require(next(iterator,None) is None,"trailing window")
    for f in [seed,*run.fields(seed)]:
        if not out[f,"rows"]["joint"] or not out[f,"block"]["joint"]:
            require(histories[f,"rows"]==histories[f,"block"],"different with no multi-row opportunity")
    return out


def origin(seed,history):
    require(bool(history)==(sum(v["ticks"] for v in history.values())>0),"empty history")
    row=dict(seed=seed,entered=int(bool(history)))
    for arm in run.ARMS:
        row[arm+"_original"]=history[seed,arm]["survival"] if history else 0
        for metric in METRICS:
            row[arm+"_"+metric]=sum(history[k,arm][metric] for k in run.fields(seed)) if history else 0
    return row


def totals(all_histories):
    for group,n in (("original",1),("fresh",4)):
        for arm in run.ARMS+(("silent",) if group=="original" else ()):
            rows=[v for seed,h in all_histories.items() for (f,l),v in h.items()
                  if l==arm and (seed==f)==(group=="original")]
            require(len(rows)==n*len(all_histories),"wrong arm size")
            yield dict(group=group,arm=arm,scheduled=n*len(run.ref.SEEDS),entered=len(rows),
                       **{k:sum(v[k] for v in rows) for k in ("survival","alive",*TOTALS)},
                       **{"fields_"+k:sum(bool(v[k]) for v in rows)
                          for k in ("switched","changed","mosaics","expressed","choices","food")})


def compare(origins,first,second,metric):
    require((first,second) in PAIRS and metric in METRICS,"unplanned comparison")
    diffs=[row[first+"_"+metric]-row[second+"_"+metric] for row in origins]
    wins=sum(d>0 for d in diffs)
    losses=sum(d<0 for d in diffs)
    n=wins+losses
    # Sum all outcomes at least as imbalanced as observed. The earlier helper
    # independently doubles the smaller tail.
    p=Fraction(sum(comb(n,k) for k in range(n+1) if abs(n-2*k)>=abs(wins-losses)),2**n)
    ref=exact(diffs)
    require(ref["p"]==float(p) and (ref["wins"],ref["losses"])==(wins,losses),"sign calculation")
    adjusted=min(Fraction(1),p*6)
    return dict(first=first,second=second,metric=metric,wins=wins,losses=losses,
                ties=len(diffs)-n,net=sum(diffs),p=float(p),adjusted=float(adjusted),
                passed=int(adjusted<Fraction(1,20)))
