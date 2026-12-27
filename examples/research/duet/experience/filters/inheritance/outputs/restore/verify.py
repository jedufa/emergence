"""Verify the fourth-reading withdrawal histories including survival, exposure and exact matches."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
from struct import unpack_from
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.filters.inheritance.outputs.restore import run
from examples.research.duet.experience.filters.inheritance.outputs import verify as v
from examples.research.duet.experience.filters import analyze as a
from examples.research.duet.experience.filters.inheritance.screen import expressed
from examples.research.duet.experience.upkeep.run import require

HEADER=run.HEADER
MODES=run.GROUPS
STATS=["delayed" if x=="prior" else x for x in v.STATS if x not in ("curve","gap")]
BRANCHES=["source"]*24+["entry"]*4+[label for label in MODES for _ in range(4)]
PRE=v.measure.run.SPEC[:24]+[("blind",i) for i in range(1,5)]


def baseline():
    wanted=set(run.select())
    rows=v.ref.reader(v.ref.audit.join(run.base.DATA,v.ref.HEADER),v.ref.HEADER)
    controls={}
    for seed in run.base.ref.SEEDS:
        part=v.measure.restore(rows)
        if seed in wanted:
            controls[seed]=part[:24]+part[32:36]
    require(next(rows,None) is None,"trailing reference")
    hashes={(int(r["seed"]),r["phase"]):r["sha256"] for r in v.read(run.base.DATA/"states.csv")}
    return controls,hashes


def collect(raw,alt,seeds):
    require({x.name for x in raw.iterdir()}==set(map(str,seeds)) and
            {x.name for x in alt.iterdir()}=={str(run.FOCUS)},"raw inventory")
    for seed in seeds:
        path=raw/str(seed)
        if seed==run.FOCUS:
            require(v.inventory(path)==v.inventory(alt/str(seed)),"alternate drift")
        prefix=sha256((path/"prefix").read_bytes()).hexdigest()
        with (path/"windows").open(newline="") as src:
            rows=csv.reader(src)
            for label in BRANCHES:
                row=next(rows,[])
                require(len(row)+2==len(HEADER),"raw history")
                yield [label,prefix,*row]
            require(next(rows,None) is None,"extra windows")


def terminal_frame(buf,seed,entry,final,births,mutations):
    h=unpack_from("<19Q",buf)
    require(h[1]==h[5]==86400 and h[13]==seed and not h[4] and h[2]==257+births and
            h[10]==h[15]==births and h[11]==h[17]==mutations and h[12]==h[18]==16*births and
            h[3]+h[16]==256+births,"final lifecycle")
    agents=a.census(buf,86400,final["active"])
    count=width=0
    for pair,state,_,history in agents.values():
        require(set(pair)<=entry,"new strand")
        units=a.unroll(expressed(pair),len(state),history)
        require(tuple(x.actual for x in units)==state,"actual state")
        count+=any(u.gain and u.oriented==(0,-1,0,1) for u in units)
        width+=len(state)
    require(width==final["power"],"terminal width")
    return sha256(buf).hexdigest(),count


def alias(row):
    # The existing validator accepts only a fixed set of phases. All eight
    # challenge windows share one increasing clock, with audit probes disabled.
    stripped=v.strip(["",*row])
    ix=v.ref.HEADER.index("phase")
    if row[0]!="source":
        require(stripped[ix]==("restore" if row[0]=="restore" else "fourth"),"applied phase")
        stripped[ix]="blind"
    return stripped


def summary(seed,ends,profiles):
    bits="".join(str(int(r["live"]>0)) for r in ends)
    def outcomes(i,j):
        return int(profiles[i]==profiles[j])
    def state(i,j):
        return int(bool(ends[i]["live"]) and ends[i]["sha256"]==ends[j]["sha256"])
    return dict(seed=seed,pattern=bits,**{r["branch"]:r["live"] for r in ends},
                focal_pattern=int(bits=="0110"),kept_history=outcomes(1,2),restored_history=outcomes(0,3),
                kept_frame=state(1,2),restored_frame=state(0,3))


def observe(seed,rows,original,hashes,raw=None,terminal=None):
    require(len(rows)==44 and all(r[0]==b and len(r)==len(HEADER) for r,b in zip(rows,BRANCHES)),
            "branch inventory")
    require([v.strip(["",*r]) for r in rows[:28]]==original,"reference rows")
    require(all(not any(map(int,r[2:12])) for r in rows[:24]),"intervention in development")
    prior=[alias(r) for r in rows[:28]]
    t=v.long_analysis.validate(seed,"S2400",prior,study=v.measure,spec=PRE)
    for i,r in enumerate(rows[24:28],1):
        v.check_delta(["",*r],"all",t["blind",i])
        require(not t["blind",i]["curve"] and not t["blind",i]["gap"],"classifier")
    if raw:
        path=raw/str(seed)
        names={"prefix","windows","receipts","prefix.source","prefix.fourth"}
        sizes=[]
        for phase,label,i in [("source","source",24),("fourth","blind",4)]:
            buf=(path/f"prefix.{phase}").read_bytes()
            require(sha256(buf).hexdigest()==hashes[seed,phase],"entry frame")
            sizes.append(len(buf))
            births,mutations=[sum(t[x][k] for x in PRE if phase!="source" or x[0]=="source")
                             for k in ("births","native_mutations")]
            pairs=set(v.frames.details(buf,seed,phase,t[label,i],births,mutations))
            if phase=="source":
                source=pairs
            else:
                require(pairs<=source,"inherited strands")
    episodes=[]
    profiles=[]
    for j,label in enumerate(MODES):
        chunk=rows[28+j*4:32+j*4]
        spec=PRE+[("blind",i) for i in range(5,9)]
        table=v.long_analysis.validate(seed,"S2400",prior+list(map(alias,chunk)),study=v.measure,spec=spec)
        values=[table["blind",i] for i in range(5,9)]
        profiles.append([{k:n for k,n in obs.items() if k not in v.measure.IGNORED} for obs in values])
        for r,obs in zip(chunk,values):
            v.check_delta(["",*r],v.MODES[j],obs)
            require(obs["eligible_rows"]>=4*obs["eligible_age"] and not obs["curve"] and not obs["gap"],
                    "fourth eligibility")
            obs["delayed"]=obs["prior"]
        final=values[-1]
        record=dict(seed=seed,branch=label,live=final["active"],
                    **{k:sum(obs[k] for obs in values) for k in STATS})
        if raw:
            frame=path/f"prefix.{j}"
            require(frame.is_file()==bool(record["live"]),"retained state")
            digest,carriers="",0
            if record["live"]:
                buf=frame.read_bytes()
                sizes.append(len(buf))
                names.add(frame.name)
                digest,carriers=terminal_frame(buf,seed,pairs,final,births+record["births"],mutations)
        else:
            digest,carriers=terminal[seed,label]
        require(0<=carriers<=record["live"] and
                (bool(re.fullmatch("[0-9a-f]{64}",digest)) if record["live"] else digest==""),
                "terminal census")
        episodes.append(dict(**record,delayed_carriers=carriers,sha256=digest))
    if raw:
        require({x.name for x in path.iterdir()}==names and
                (path/"receipts").read_text()=="".join(f"{n} {n}\n" for n in sizes),"receipt")
    return episodes,summary(seed,episodes,profiles)


def verify(data,raw=None,alt=None,write=False):
    controls,hashes=baseline()
    seeds=list(controls)
    terminal=None
    if raw:
        rows=list(collect(raw,alt,seeds))
    else:
        rows=list(v.ref.reader((data/"windows.csv").read_bytes(),HEADER))
        terminal={(int(r["seed"]),r["branch"]):(r["sha256"],int(r["delayed_carriers"]))
                  for r in v.read(data/"episodes.csv")}
    require(len(rows)==44*len(seeds),"window count")
    episodes,cases=[],[]
    for i,seed in enumerate(seeds):
        series,case=observe(seed,rows[44*i:44*i+44],controls[seed],hashes,raw,terminal)
        episodes.extend(series)
        cases.append(case)
    files={"windows.csv":v.ref.audit.encode(HEADER,rows),"episodes.csv":v.ref.render(episodes),
           "patterns.csv":v.ref.render(cases)}
    if write:
        data.mkdir()
        for name,blob in files.items():
            (data/name).write_bytes(blob)
    require(set(files)=={p.name for p in data.iterdir()} and
            all((data/k).read_bytes()==val for k,val in files.items()),"evidence mismatch")
    print("All",len(seeds),"origins",Counter(c["pattern"] for c in cases))
    print("Focus",cases[seeds.index(run.FOCUS)])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=HERE/"data")
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--alt",type=Path)
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    if bool(args.raw)!=bool(args.alt) or (args.write and not args.raw):
        cli.error("supply both --raw and --alt to check raw records or create data")
    verify(args.data,args.raw,args.alt,args.write)
