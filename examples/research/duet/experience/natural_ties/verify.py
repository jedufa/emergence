"""Regenerate the matched forecasts, paired survival tests and intervention audit."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import re
from struct import unpack_from
import sys
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.natural_ties import run, forecast as f
from examples.research.duet.experience.opening.gradual.audit import split
from examples.research.duet.experience.origin_link import cohort, trace
from examples.research.duet.experience.upkeep.analyze import require, exact

DATA=HERE/"data"
TOTALS=("ticks","decisions","births","paid","native_mutations","checked_copies",
        "tie_possible","other_possible","eligible_age","unequal_readings","altered")
CONTROL=list(f.ROSTER)[::9][:2]


def check_keys(archive=None):
    seen=run.origins.recent() | set(run.ref.SEEDS) | set(run.earlier.FIELDS)
    if archive:
        seen.update(run.origins.historical(archive))
    keys={x for items in f.ROSTER.values() for x in items}
    require(len(keys)==76 and not keys&seen,"field reuse")
    print("New fields distinct from",len(seen),"earlier checked keys.")


def receipts(folder,tags):
    names=["prefix."+t+".z" for t in tags]
    require({p.name for p in folder.iterdir()}=={"windows","receipts","prefix.z",*names},
            "unexpected or missing files")
    lengths=[len(zlib.decompress((folder/n).read_bytes())) for n in names]
    require((folder/"receipts").read_text()=="".join(f"{n} {n}\n" for n in lengths),"frame lengths")


def compare_alt(root,ref):
    require({p.name for p in root.iterdir()}==set(map(str,CONTROL)),"wrong alternate cohort")
    for seed in CONTROL:
        def files(folder):
            return {p.name:zlib.decompress(p.read_bytes()) if p.suffix==".z" else p.read_bytes()
                    for p in (folder/str(seed)).iterdir()}
        require(files(root)==files(ref),f"alternate replay differs at {seed}")


def check_frame(seed,blob,obs,strands,births,mutations):
    h=unpack_from("<19Q",blob)
    require(h[1]==h[5]==int(obs["start"])+int(obs["ticks"]) and h[13]==seed and h[4]==0 and
            h[2]==257+births and h[10]==h[15]==births and h[11]==h[17]==mutations and
            h[12]==h[18]==16*births and h[3]+h[16]==256+births and h[3]==int(obs["active"]),
            "terminal lifecycle")
    agents=trace.snapshot(blob)
    width=deep=0
    for copies,state,age,readings in agents.values():
        require(set(copies)<=strands,"novel strand after freeze")
        graph=trace.express([trace.Material(w,dict(zip(trace.layout(w),v,strict=True)),{}) for w,v in copies])
        require(len(readings)==min(age,6) and trace.reconstruct(graph,len(state),readings)==state,
                "genuine terminal memory")
        width+=len(state)
        deep+=cohort.deep(graph,len(state))
    require(len(agents)==h[3] and width==int(obs["power"]) and deep==int(obs["deep"]),
            "terminal census")


def gate(obs,mode):
    a,b=[int(obs[k]) for k in ("tie_possible","other_possible")]
    require(min(a,b)>=0 and a+b<=int(obs["decisions"]),"impossible gate counts")
    require(not int(obs["sampled"]) and not any(int(obs[k]) for k in run.PROBES),
            "measurement on a test field")
    if mode:
        require((4 if mode<=3 else 3)*(a+b)<=int(obs["exposure"]),"insufficient width")
        expected=(a+b,a,b)[(mode-1)%3]
    else:
        require(not a+b,"gate enabled on control")
        expected=0
    require(int(obs["eligible_age"])==expected,"incorrect gate")


def branch(seed,field,mode,history,rows):
    require(len(rows)==4 and all(int(r["field"])==field and int(r["mode"])==mode for r in rows),
            "field or treatment mismatch")
    f.continuation(seed,history,rows)
    for r in rows:
        gate(r,mode)
    return dict(seed=seed,field=field,branch=run.MODES[mode],live=int(rows[-1]["active"]),
                **{k:sum(int(r[k]) for r in rows) for k in TOTALS})


def history_match(control,other):
    # A branch may diverge only after replacement changed a score.
    omitted={"mode","tie_possible","other_possible","eligible_age","unequal_readings"}
    for x,y in zip(control,other,strict=True):
        if int(y["altered"]):
            break
        require(all(v==x[k] for k,v in y.items() if k not in omitted),
                "history divergence without a changed score")


def contrast(summary,op,first):
    delta=[v[first]-v[op+"_tie"] for v in summary]
    w,l=sum(x>0 for x in delta),sum(x<0 for x in delta)
    n=w+l
    p=Fraction(sum(comb(n,k) for k in range(n+1) if abs(n-2*k)>=abs(w-l)),2**n)
    ref=exact(delta)
    require((ref["wins"],ref["losses"],ref["p"])==(w,l,float(p)),"sign tests disagree")
    return dict(first=first,second=op+"_tie",wins=w,losses=l,ties=len(delta)-n,
                sum_difference=sum(delta),p=p,adjusted=min(1,p*4),passed=int(w>l and 4*p<Fraction(1,20)))


def summarize(outcomes,forecasts):
    origins=[]
    for seed,assignment in f.ROSTER.items():
        fields=[v for v in outcomes if v["seed"]==seed]
        require([v["field"] for v in fields]==assignment[1:],"missing outcome")
        counts={mode:sum(v[mode]>0 for v in fields) for mode in run.MODES}
        exacts={}
        for op in run.OPERATIONS:
            exacts[op+"_pattern"]=sum(v[op+"_pattern"]=="1001" for v in fields)
        origins.append(dict(seed=seed,**counts,**exacts))
    tests=[contrast(origins,op,first) for op in run.OPERATIONS for first in ("control",op+"_unequal")]
    scores=[]
    errors=[]
    for mode in run.MODES:
        cells=[0]*4
        for obs,pred in zip(outcomes,forecasts,strict=True):
            require((obs["seed"],obs["field"])==(int(pred["seed"]),int(pred["field"])),"forecast order")
            expected=int(pred[mode])
            saw=int(obs[mode]>0)
            cells[2*expected+saw]+=1
            if saw!=expected:
                errors.append(dict(seed=obs["seed"],field=obs["field"],branch=mode,
                                   predicted_alive=expected,observed_live=obs[mode]))
        scores.append(dict(branch=mode,survived=cells[1]+cells[3],both_alive=cells[3],
                           both_dead=cells[0],unexpected_alive=cells[1],unexpected_dead=cells[2]))
    return origins,tests,scores,errors


def all_tables(data=DATA,raw=None,measurement=None):
    previous=iter(run.read(f.DATA/"windows.csv"))
    forecasts=run.read(f.DATA/"forecast.csv")
    windows=[]
    episodes=[]
    outcomes=[]
    if raw:
        old_frames={int(v["seed"]):v for v in run.read(f.DATA/"frames.csv")}
        require({p.name for p in raw.iterdir()}==set(map(str,f.ROSTER)),"missing origins")
    else:
        stored=iter(r for part in sorted(data.glob("windows_*.csv")) for r in run.read(part))
        digests={(int(r["seed"]),int(r["field"]),r["branch"]):r["sha256"]
                 for r in run.read(data/"episodes.csv")}
    for seed,fields in f.ROSTER.items():
        history=[next(previous) for _ in range(28)]
        probe=next(previous)
        if raw:
            folder=raw/str(seed)
            measured=measurement/str(seed) if measurement else None
            raw_rows=f.raw_rows(folder)
            require(raw_rows[:28]==history and len(raw_rows)==112,"initial windows differ")
            rows=iter(raw_rows[28:])
            for name in ("source","entry"):
                buf=f.frame(folder,name)
                require(sha256(buf).hexdigest()==old_frames[seed][name],"initial frame digest")
                if measured:
                    require(buf==f.frame(measured,name),"initial frame differs")
            strands={x for pair,*_ in trace.snapshot(f.frame(folder,"entry")).values() for x in pair}
            births,mutations=(sum(int(r[k]) for r in history) for k in ("births","native_mutations"))
            tags=["source","entry"]
            if measured:
                probe_tags=tags.copy()
                if int(probe["active"]):
                    name=f"{fields[0]}.-2"
                    probe_tags.append(name)
                    check_frame(seed,f.frame(measured,name),probe,strands,births+int(probe["births"]),mutations)
                receipts(measured,probe_tags)
        else:
            rows=stored
        for field in fields[1:]:
            live={}
            for mode,name in enumerate(run.MODES):
                block=[next(rows) for _ in range(4)]
                windows.extend(block)
                result=branch(seed,field,mode,history,block)
                live[name]=result["live"]
                if raw:
                    digest=""
                    if live[name]:
                        label=f"{field}.{mode}"
                        tags.append(label)
                        buf=f.frame(folder,label)
                        check_frame(seed,buf,block[-1],strands,births+result["births"],mutations)
                        digest=sha256(buf).hexdigest()
                else:
                    digest=digests[seed,field,name]
                require(re.fullmatch("[a-f0-9]{64}",digest) if live[name] else not digest,"frame digest")
                if not mode:
                    reference,digest0=block,digest
                else:
                    history_match(reference,block)
                    if not result["altered"]:
                        require(digest==digest0,"frame drift without a changed score")
                episodes.append(dict(**result,sha256=digest))
            def pattern(op):
                return "".join(str(int(live[n]>0)) for n in ("control",op+"_all",op+"_tie",op+"_unequal"))
            outcomes.append(dict(seed=seed,field=field,**live,D_pattern=pattern("D"),C_pattern=pattern("C")))
        if raw:
            receipts(folder,tags)
    if not raw:
        require(next(stored,None) is None,"trailing windows")
    origins,tests,scores,errors=summarize(outcomes,forecasts)
    tables={name.replace("entered","windows"):buf for name,buf in split(f.render(windows))}
    for name,records in (("episodes",episodes),("outcomes",outcomes),("origins",origins),
                         ("tests",tests),("predictions",scores)):
        tables[name+".csv"]=f.render(records)
    tables["errors.csv"]=f.render(errors,["seed","field","branch","predicted_alive","observed_live"])
    receipt=dict(origins=len(origins),fields=len(outcomes),branches=len(episodes),
                 windows=len(windows),births=sum(v["births"] for v in episodes),
                 forecast_sha256=sha256((f.DATA/"forecast.csv").read_bytes()).hexdigest(),
                 files={k:sha256(v).hexdigest() for k,v in tables.items()})
    tables["records.json"]=(json.dumps(receipt,indent=2)+"\n").encode()
    return tables


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--raw",type=Path,help="parent of probe, probe-alt, test and test-alt")
    cli.add_argument("--archive",type=Path,help="optional earlier evidence data directory")
    cli.add_argument("--reuse-measurement",action="store_true",
                     help="verify archived measurement tables and hashes without rerunning the probe fields")
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    if (args.write or args.reuse_measurement) and not args.raw:
        cli.error("--write and --reuse-measurement require --raw")
    check_keys(args.archive)
    raw=measurement=None
    if args.raw:
        raw=args.raw/"test"
        if not args.reuse_measurement:
            measurement=args.raw/"probe"
            compare_alt(args.raw/"probe-alt",measurement)
        else:
            print("Using archived decisions. Checking entry digests on new test runs.")
        compare_alt(args.raw/"test-alt",raw)
    f.compare(f.generate(measurement),f.DATA,False)
    tables=all_tables(args.data,raw,measurement)
    f.compare(tables,args.data,args.write)
    print("Verified 19 histories, 57 food fields, 399 branches and all forecasts.")
    print(tables["tests.csv"].decode(),end="")


if __name__=="__main__":
    main()
