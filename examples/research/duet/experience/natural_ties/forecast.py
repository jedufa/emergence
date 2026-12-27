"""Validate entry histories and issue field predictions from untouched choices."""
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
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.natural_ties import run
from examples.research.duet.experience.origin_link.independent.verify import render
from examples.research.duet.experience.origin_link.no_new import measure
from examples.research.duet.experience.upkeep.run import require

DATA=HERE/"measurement"
ROSTER=run.roster()


def references():
    """Only original, ordinary windows. No private restriction feeds this study."""
    windows={s:[] for s in ROSTER}
    states={}
    for panel in run.PANELS:
        for path in sorted((panel/"data").glob("entered_*.csv")):
            for obs in run.read(path):
                s=int(obs["seed"])
                if s in ROSTER and obs["phase"] in ("source","hard"):
                    windows[s].append(obs)
        for obs in run.read(panel/"data/states.csv"):
            s=int(obs["seed"])
            phase=obs.get("phase",obs.get("boundary"))
            if s in ROSTER and phase in ("source","hard","end"):
                states[s,"source" if phase=="source" else "entry"]=obs["sha256"]
    require(len(states)==38 and all(len(r)==28 for r in windows.values()),"missing references")
    return windows,states


def raw_rows(folder):
    digest=sha256(zlib.decompress((folder/"prefix.z").read_bytes())).hexdigest()
    n=len(run.EXTRA)
    with (folder/"windows").open(newline="") as src:
        return [dict(zip(run.HEADER,[*r[:n],digest,*r[n:]],strict=True)) for r in csv.reader(src)]


def frame(folder,tag):
    return zlib.decompress((folder/("prefix."+tag+".z")).read_bytes())


def original(seed,rows,expected,folder=None):
    windows,digests=expected
    for obs,old in zip(rows,windows[seed],strict=True):
        require(all(obs[k]==v for k,v in old.items()),"changed development or challenge")
        require(int(obs["mode"])==-1 and int(obs["field"])==seed and
                not any(int(obs[k]) for k in run.EXTRA[2:]),"early changes")
    if folder:
        for label in ("source","entry"):
            require(sha256(frame(folder,label)).hexdigest()==digests[seed,label],"entry digest")


def continuation(seed,history,rows):
    # Reuse the life-cycle checks for one long high-risk phase. The generic
    # accounting code expects zero replacement counts under this branch name.
    # Check actual replacement counts and eligibility separately below.
    material=[]
    for r in history+rows:
        record=[r[k] for k in run.ref.HEADER]
        if r["phase"]=="frozen":
            record[run.ref.HEADER.index("phase")]="hard"
            record[run.ref.HEADER.index("altered")]="0"
        material.append(record)
    spec=run.ref.follow.SOLO+[("hard",5+i) for i in range(len(rows))]
    measure.long_analysis.validate(seed,"S2400",material,study=measure,spec=spec)
    for r in rows:
        require(r["phase"]=="frozen" and not any(int(r[k]) for k in run.ref.MUTATION) and
                int(r["checked_copies"])==2*int(r["births"]) and not int(r["empty_payers"]) and
                not int(r["checks"]) and int(r["paid"])==int(r["billed"]),"continuation changed")
        require(0<=int(r["altered"])<=int(r["unequal_readings"])<=int(r["eligible_age"])<=
                int(r["decisions"]),"incorrect exposure")


def flag(n,a,m,b):
    require(0<=a<=n and 0<=b<=m,"invalid choice counts")
    return int(min(n,m)>=1000 and 100*a>=n and a*m>=2*b*n)


def profile(seed,op,r):
    x={k[len(op)+1:]:int(r[k]) for k in run.PROBES if k.startswith(op+"_")}
    require(min(x.values())>=0,"negative counts")
    for group in ("tie","other"):
        n,d,s,c,f,g=(x[f"{group}_{k}"] for k in run.COUNTS)
        require(f+g<=c<=s<=d<=n,"impossible matched action counts")
        require(x["both"]+x[group+"_only"]<=c,"matched responders")
    n,a,m,b=[x[k] for k in ("tie_eligible","tie_actions","other_eligible","other_actions")]
    pairs=sum(x[k] for k in ("neither","tie_only","other_only","both"))
    require(pairs<=min(n,m) and n+m<=int(r["sampled"]),"excess probes")
    def rate(a,b):
        return Fraction(a,b) if b else None
    return dict(seed=seed,field=r["field"],age=op,**x,pairs=pairs,tie_rate=rate(a,n),other_rate=rate(b,m),
                tie_changed_input_rate=rate(a,x["tie_input"]),other_changed_input_rate=rate(b,x["other_input"]),
                flag=flag(n,a,m,b))


def predict(seed,profiles):
    d,c=(x["flag"] for x in profiles)
    for field in ROSTER[seed][1:]:
        yield dict(seed=seed,field=field,control=1,D_all=1-d,D_tie=1-d,D_unequal=1,
                   C_all=1-c,C_tie=1-c,C_unequal=1)


def generate(raw=None,data=DATA):
    prior=references()
    predictions=[]
    windows=[]
    profiles=[]
    states=[]
    if raw:
        require({p.name for p in raw.iterdir()}==set(map(str,ROSTER)),"missing origins")
    else:
        stored=iter(run.read(data/"windows.csv"))
        digests={int(r["seed"]):r["measurement"] for r in run.read(data/"frames.csv")}
    for seed,fields in ROSTER.items():
        folder=raw/str(seed) if raw else None
        rows=raw_rows(folder) if raw else [next(stored) for _ in range(29)]
        require(len(rows)==29,"missing diagnostic")
        original(seed,rows[:28],prior,folder)
        continuation(seed,rows[:28],rows[28:])
        r=rows[28]
        require(int(r["field"])==fields[0] and int(r["mode"])==-2 and
                not any(int(r[k]) for k in ["tie_possible","other_possible","eligible_age"]),
                "misassigned diagnostic")
        samples=sum(t%5==2 for t in range(72000,72000+int(r["ticks"])))
        require(samples<=int(r["sampled"])<=min(int(r["decisions"]),512*samples),"probe schedule")
        items=[profile(seed,op,r) for op in run.OPERATIONS]
        profiles.extend(items)
        predictions.extend(predict(seed,items))
        windows.extend(rows)
        if raw:
            tag=f"{fields[0]}.-2"
            digest=sha256(frame(folder,tag)).hexdigest() if int(r["active"]) else ""
        else:
            digest=digests[seed]
        require(bool(digest)==bool(int(r["active"])) and len(digest) in (0,64),"terminal frame")
        states.append(dict(seed=seed,source=prior[1][seed,"source"],entry=prior[1][seed,"entry"],
                           measurement=digest))
    if not raw:
        require(next(stored,None) is None,"trailing window")
    tables={"windows.csv":render(windows),"frames.csv":render(states),
            "profiles.csv":render(profiles),"forecast.csv":render(predictions)}
    hashes={k:sha256(v).hexdigest() for k,v in tables.items()}
    tables["records.json"]=(json.dumps(hashes,indent=2)+"\n").encode()
    return tables


def compare(tables,data,write):
    if write:
        data.mkdir()
        for name,blob in tables.items():
            (data/name).write_bytes(blob)
    require(set(p.name for p in data.iterdir())==set(tables) and
            all((data/k).read_bytes()==v for k,v in tables.items()),"table drift")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    if args.write and not args.raw:
        cli.error("--write requires --raw")
    compare(generate(args.raw,args.data),args.data,args.write)
    print("Validated 532 ordinary reporting windows, 19 measurements and 57 forecasts.")
