"""Audit the A=B gate, compare historical paths and recompute both fresh-field tests."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[8]))
from examples.research.duet.experience.filters.inheritance.outputs.older import verify as v
from examples.research.duet.experience.filters.inheritance.outputs.older.ties import run
from examples.research.duet.experience.upkeep.analyze import exact, require

DATA=HERE/"data"
SEED=run.old.SEED
PREVIOUS=run.old.FIELDS
HEADER=run.HEADER
MODES=run.MODES
require(len(set(HEADER))==len(HEADER),"duplicate column")


def raw_tables(folder,groups):
    require({p.name for p in folder.iterdir()}=={str(g[0]) for g in groups},"workers")
    start=None
    rows={}
    frames={}
    for group in groups:
        root=folder/str(group[0])
        digest=sha256((root/"prefix").read_bytes()).hexdigest()
        with (root/"windows").open(newline="") as src:
            raw=[[*r[:2],digest,*r[2:]] for r in csv.reader(src)]
        require(len(raw)==28+16*len(group) and all(len(r)==len(HEADER) for r in raw),"window count")
        if start is None:
            start=raw[:28]
        require(start==raw[:28],"prehistory mismatch")
        for i,key in enumerate(group):
            rows[key]=raw[28+16*i:44+16*i]
        names={"prefix","windows","receipts"}
        lengths=[]
        for key in ["source","entry",*(f"{key}.{j}" for key in group for j in range(4))]:
            path=root/("prefix."+key)
            if path.exists():
                buf=path.read_bytes()
                require(key not in frames or buf==frames[key],"frame repeated differently")
                frames[key]=buf
                names.add(path.name)
                lengths.append(len(buf))
        require({p.name for p in root.iterdir()}==names and
                (root/"receipts").read_text()=="".join(f"{n} {n}\n" for n in lengths),"raw receipts")
    return start,rows,frames


def lift(row):
    # Reuse the older driver's validation of D-to-E under its former mode number.
    label=row[1] if row[1] in ("-1","0") else "2"
    return [row[0],label,row[2],*row[3+len(run.EXTRA):]]


def check_gate(row,obs,mode):
    keys=dict(zip(run.EXTRA,map(int,row[3:3+len(run.EXTRA)]),strict=True))
    require(min(keys.values())>=0,"negative observation")
    tied,other=keys["tie_possible"],keys["non_tie_possible"]
    require(tied+other<=obs["eligible_age"] and 4*(tied+other)<=obs["exposure"]
            and obs["available"]==(0,tied+other,tied,other)[mode],"wrong equality gate")
    for group in ("tie","non_tie"):
        n,sampled,scores,choices,gather,rest=[keys[group+"_"+k] for k in run.KEYS]
        require(gather+rest<=choices<=scores<=sampled<=n,"impossible probe")
    require(keys["tie_sampled"]+keys["non_tie_sampled"]<=obs["samples"],"sample count")
    for k in ("scores","actions","gather","rest"):
        name="choices" if k=="actions" else k
        require(keys["tie_"+k]+keys["non_tie_"+k]==obs["D_to_E_"+name],"probe partition")
    return keys


def summarize(field,records):
    outcomes={r["branch"]:r["live"] for r in records}
    require(list(outcomes)==list(MODES),"branch order")
    bits="".join(str(int(x>0)) for x in outcomes.values())
    return dict(field=field,panel="earlier" if field in PREVIOUS else "fresh",
                pattern=bits,forecast_match=int(bits=="1001"),**outcomes)


def contrasts(cases):
    fresh=[r for r in cases if r["panel"]=="fresh"]
    require([r["field"] for r in fresh]==run.FRESH,"fresh fields")
    for first in ("baseline","different_only"):
        pairs=[(bool(r[first]),bool(r["ties_only"])) for r in fresh]
        w,l=pairs.count((True,False)),pairs.count((False,True))
        n=w+l
        tail=sum(comb(n,k) for k in range(n+1) if abs(n-2*k)>=abs(w-l))
        p=Fraction(tail,2**n)
        ref=exact([int(a)-int(b) for a,b in pairs])
        require((ref["wins"],ref["losses"],ref["p"])==(w,l,float(p)),"exact sign check")
        yield dict(first=first,second="ties_only",both=pairs.count((True,True)),neither=pairs.count((False,False)),
                   wins=w,losses=l,ties=len(fresh)-n,p=p,adjusted=min(1,2*p),
                   passed=int(w>l and 2*p<Fraction(1,20)))


def previous_rows():
    raw=list(v.parent.ref.reader((v.DATA/"windows.csv").read_bytes(),v.HEADER))
    states={(int(r["field"]),r["branch"]):r["sha256"] for r in v.parent.read(v.DATA/"episodes.csv")}
    require(len(raw)==108,"previous windows")
    return raw,states


def analyze(rows,frames=None,stored=None):
    require(len(rows)==284 and all(len(row)==len(HEADER) for row in rows),"window coverage")
    original,states=previous_rows()
    expected,digests=v.reference()
    prior=[lift(r) for r in rows[:28]]
    require(original[:28]==prior and all(not any(map(int,r[3:3+len(run.EXTRA)])) for r in rows[:28]),
            "development or first challenge changed")
    pre=v.validate_entry(prior,expected)
    births=sum(w["births"] for w in pre.values())
    mutations=sum(w["native_mutations"] for w in pre.values())
    if frames is not None:
        for phase,label,n in (("source","source",24),("entry","third",4)):
            data=frames.pop(phase)
            require(sha256(data).hexdigest()==digests[phase],"previous frame mismatch")
            count=births if phase=="entry" else sum(pre["source",i]["births"] for i in range(1,25))
            material=set(v.parent.frames.details(data,SEED,phase,pre[label,n],count,mutations))
            if phase=="source":
                source=material
            else:
                require(material<=source and len(material)==1,"entry material")
    episodes,probes,cases=[],[],[]
    for i,field in enumerate(run.FIELDS):
        for j,mode in enumerate(MODES):
            pos=28+16*i+4*j
            chunk=rows[pos:pos+4]
            require(all(r[:2]==[str(field),str(j)] for r in chunk),"branch labels")
            lifted=[lift(r) for r in chunk]
            values=v.check_branch(lifted,field,2 if j else 0,expected)
            extra=[check_gate(r,obs,j) for r,obs in zip(chunk,values,strict=True)]
            if not j:
                baseline=values
                probes.append(dict(field=field,samples=sum(w["samples"] for w in values),
                                   **{k:sum(x[k] for x in extra) for k in run.EXTRA}))
            record=v.aggregate(field,2 if j else 0,values,baseline)
            record["branch"]=mode
            for key in ("tie_possible","non_tie_possible"):
                record[key]=sum(x[key] for x in extra)
            if frames is not None:
                key=f"{field}.{j}"
                require((key in frames)==bool(record["live"]),"unexpected frame")
                digest=""
                if record["live"]:
                    data=frames.pop(key)
                    v.final_state(data,values[-1],material,births+record["births"],mutations)
                    digest=sha256(data).hexdigest()
            else:
                digest=stored[field,mode]
            require(bool(re.fullmatch("[0-9a-f]{64}",digest)) if record["live"] else digest=="",
                    "terminal digest")
            if not j:
                baseline_hash=digest
            elif not record["older_scores"]:
                require(baseline_hash==digest,"frame drift without a changed score")
            if field in PREVIOUS and j<2:
                p=28+20*i+8*j
                require(lifted==original[p:p+4] and digest==states[field,v.MODES[2*j]],
                        "previous baseline or unconditional intervention changed")
            episodes.append(dict(**record,sha256=digest))
        cases.append(summarize(field,episodes[-4:]))
    require(not frames,"extra frames")
    tests=list(contrasts(cases))
    tables={"windows.csv":v.parent.ref.audit.encode(HEADER,rows),
            "episodes.csv":v.parent.ref.render(episodes),"probes.csv":v.parent.ref.render(probes),
            "outcomes.csv":v.parent.ref.render(cases),"tests.csv":v.parent.ref.render(tests)}
    receipt=dict(source=digests["source"],entry=digests["entry"],joint_pass=all(t["passed"] for t in tests),
                 records={n:sha256(data).hexdigest() for n,data in tables.items()})
    tables["records.json"]=(json.dumps(receipt,indent=2)+"\n").encode()
    return tables


def verify(data,raw=None,alt=None,write=False):
    if raw:
        pre,series,frames=raw_tables(raw,run.groups(False))
        start,repeats,checked=raw_tables(alt,run.groups(True))
        require(start==pre and all(series[k]==r for k,r in repeats.items()),"alternate observations")
        require(checked=={k:buf for k,buf in frames.items() if k in ("source","entry")
                          or int(k.split(".")[0]) in repeats},"alternate frames")
        rows=pre+[r for f in run.FIELDS for r in series[f]]
        tables=analyze(rows,frames=frames)
    else:
        rows=list(v.parent.ref.reader((data/"windows.csv").read_bytes(),HEADER))
        stored={(int(r["field"]),r["branch"]):r["sha256"] for r in v.parent.read(data/"episodes.csv")}
        tables=analyze(rows,stored=stored)
    if write:
        data.mkdir()
        for name,blob in tables.items():
            (data/name).write_bytes(blob)
    require({p.name for p in data.iterdir()}==set(tables) and
            all((data/n).read_bytes()==val for n,val in tables.items()),"evidence mismatch")
    print("Checked 284 observations, 64 continuations, 8 earlier paths and both planned tests.")
    if raw:
        print("Matched the prior frames, terminal checks and alternate replay on two fields.")
    cases=v.parent.read(data/"outcomes.csv")
    for panel in ("earlier","fresh"):
        print(panel,Counter(r["pattern"] for r in cases if r["panel"]==panel))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--alt",type=Path)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    if bool(args.raw)!=bool(args.alt) or (args.write and not args.raw):
        cli.error("supply both --raw and --alt to check raw records or create data")
    verify(args.data,args.raw,args.alt,args.write)
