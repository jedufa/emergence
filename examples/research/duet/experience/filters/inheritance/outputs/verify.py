"""Verify the frozen output split against the unpartitioned study and regenerate summaries."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.filters.inheritance.outputs import run
from examples.research.duet.experience.origin_link.no_new import frames, measure, verify as ref
from examples.research.duet.experience.opening import long_analysis
from examples.research.duet.experience.upkeep.run import require

MODES=run.GROUPS
STATS=["ticks","decisions","births","paid","eligible_age","unequal_readings","altered",*run.EXTRA]
HEADER=["field","subset",*run.HEADER]
require(len(set(HEADER))==len(HEADER),"duplicate column")


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def baseline():
    wanted=set(run.select())
    rows=ref.reader(ref.audit.join(run.DATA,ref.HEADER),ref.HEADER)
    controls={}
    for seed in run.ref.SEEDS:
        part=measure.restore(rows)
        if seed in wanted:
            controls[seed]=part[:32]
    require(next(rows,None) is None,"trailing reference")
    hashes={(int(r["seed"]),r["phase"]):r["sha256"] for r in read(run.DATA/"states.csv")}
    return controls,hashes


def inventory(folder):
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}


def groups(seed):
    for field in [seed,*run.FIELDS]:
        for index,mode in enumerate(MODES):
            yield field,index,mode


def collect(raw,alt,seeds):
    require({x.name for x in raw.iterdir()}==set(map(str,seeds)) and
            {x.name for x in alt.iterdir()}==set(map(str,seeds[::6])),"raw inventory")
    for seed in seeds:
        path=raw/str(seed)
        if seed in seeds[::6]:
            require(inventory(path)==inventory(alt/str(seed)),"alternate drift")
        prefix=sha256((path/"prefix").read_bytes()).hexdigest()
        with (path/"windows").open(newline="") as src:
            rows=csv.reader(src)
            labels=[(seed,"source")]*24+[(f,m) for f,i,m in groups(seed) for _ in range(4)]
            for field,mode in labels:
                row=next(rows,[])
                require(len(row)+1==len(run.HEADER),"incomplete raw history")
                yield [str(field),mode,prefix,*row]
            require(next(rows,None) is None,"extra windows")


def strip(row):
    return row[2:3]+row[3+len(run.EXTRA):]


def check_delta(r,mode,values):
    keys=("eligible_age","unequal_readings","altered","decisions","exposure")
    eligible,different,actual,decisions,exposure=[values[k] for k in keys]
    count,named,prior,curve,gap,x,y,both,cancel,full=map(int,r[3:3+len(run.EXTRA)])
    require(0<=different<=eligible<=decisions and 3*eligible<=count<=min(exposure,6*eligible),
            "exposure")
    require(0<=min(prior,curve,gap) and prior+curve+gap==named<=count,"classifier")
    require(0<=cancel<=both<=min(x,y) and x+y-both<=different and x<=named and y<=count-named
            and full==x+y-both-cancel,"score decomposition")
    require((mode!="intact" or eligible==0) and
            actual==dict(intact=0,all=full,named=x,other=y)[mode],"applied subset")
    require(2*values["births"]==values["checked_copies"] and
            not any(values[k] for k in run.ref.MUTATION),"mutation or unchecked birth")
    values.update(zip(run.EXTRA,map(int,r[3:3+len(run.EXTRA)]),strict=True))


def compute(rows,raw=None,terminal=None):
    controls,hashes=baseline()
    rows=iter(rows)
    episodes=[]
    for seed,original in controls.items():
        opening=[next(rows) for _ in range(24)]
        require(all(r[:2]==[str(seed),"source"] and not any(map(int,r[3:3+len(run.EXTRA)]))
                    for r in opening) and [strip(r) for r in opening]==original[:24],"development")
        if raw:
            root=raw/str(seed)
            seen={"prefix","receipts","windows","prefix.source"}
            p=root/"prefix.source"
            sizes=[p.stat().st_size]
            require(sha256(p.read_bytes()).hexdigest()==hashes[seed,"source"],"initial state")
            t=long_analysis.validate(seed,"S2400",original[:24],study=measure,spec=run.ref.SPEC[:24])
            births,mutations=[sum(v[k] for v in t.values()) for k in ("births","native_mutations")]
            material=set(frames.details(p.read_bytes(),seed,"source",t["source",24],births,mutations))
        for field,index,mode in groups(seed):
            chunk=[next(rows) for _ in range(4)]
            require(all(r[:2]==[str(field),mode] for r in chunk),"branch order")
            part=[strip(r) for r in chunk]
            if field==seed and index<2:
                require(part==original[24+4*index:28+4*index],"original field control")
            phase="third" if index else "frozen"
            spec=run.ref.SPEC[:24]+[(phase,i) for i in range(1,5)]
            t=long_analysis.validate(seed,"S2400",original[:24]+part,study=measure,spec=spec)
            values=[t[phase,i] for i in range(1,5)]
            for r,v in zip(chunk,values,strict=True):
                check_delta(r,mode,v)
            end=values[-1]
            record=dict(seed=seed,field=field,subset=mode,live=end["active"],
                        **{k:sum(v[k] for v in values) for k in STATS})
            if raw:
                p=root/f"prefix.{field}.{index}"
                require(p.is_file()==bool(record["live"]),"frame presence")
                digest=""
                if record["live"]:
                    seen.add(p.name)
                    buf=p.read_bytes()
                    sizes.append(len(buf))
                    digest=sha256(buf).hexdigest()
                    strands=frames.details(buf,seed,phase,end,births+record["births"],mutations)
                    require(set(strands)<=material,"unseen terminal strand")
            else:
                digest=terminal[seed,field,mode]
            require(bool(re.fullmatch("[0-9a-f]{64}",digest)) if record["live"] else digest=="",
                    "state digest")
            require(field!=seed or index or digest==hashes[seed,"frozen"],"frozen terminal")
            episodes.append(dict(**record,sha256=digest))
        if raw:
            require((root/"receipts").read_text()=="".join(f"{n} {n}\n" for n in sizes)
                    and seen=={p.name for p in root.iterdir()},"state receipt")
    require(next(rows,None) is None,"trailing histories")
    return episodes


def classify(episodes):
    for pos in range(0,len(episodes),4):
        runs=episodes[pos:pos+4]
        intact,all_rows,named,other=runs
        bits="".join(str(int(r["live"]>0)) for r in runs)
        yield dict(seed=intact["seed"],field=intact["field"],pattern=bits,
                   **{r["subset"]:r["live"] for r in runs},
                   strict=int(bits=="1001"),reverse=int(bits=="1010"),
                   identical=int(bool(intact["live"]) and other["sha256"]==intact["sha256"]))


def verify(data,raw=None,alt=None,write=False):
    seeds=run.select()
    if raw:
        rows=list(collect(raw,alt,seeds))
        episodes=compute(rows,raw=raw)
    else:
        rows=[]
        for i in range(3):
            rows.extend(ref.reader((data/f"windows_{i}.csv").read_bytes(),HEADER))
        terminal={(int(r["seed"]),int(r["field"]),r["subset"]):r["sha256"]
                  for r in read(data/"episodes.csv")}
        episodes=compute(rows,terminal=terminal)
    cases=list(classify(episodes))
    files={"episodes.csv":ref.render(episodes),"patterns.csv":ref.render(cases)}
    require(len(rows)==1248 and len(cases)==60,"coverage")
    for i in range(3):
        files[f"windows_{i}.csv"]=ref.audit.encode(HEADER,rows[416*i:416*i+416])
    if write:
        data.mkdir()
        for name,blob in files.items():
            (data/name).write_bytes(blob)
    require(set(files)=={p.name for p in data.iterdir()} and
            all((data/k).read_bytes()==v for k,v in files.items()),"evidence mismatch")
    for same in (True,False):
        subset=[r for r in cases if (r["seed"]==r["field"])==same]
        print("Original" if same else "Additional",Counter(r["pattern"] for r in subset),
              "identical",sum(x["identical"] for x in subset))
    print("checked",len(episodes),"branches and",len(rows),"windows")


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
