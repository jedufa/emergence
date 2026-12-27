"""Check the known exception, individual continuation windows, probes and repeats."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from struct import unpack_from
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.filters.inheritance.outputs import verify as parent
from examples.research.duet.experience.filters.inheritance.outputs.older import run
from examples.research.duet.experience.origin_link import cohort, trace
from examples.research.duet.experience.upkeep.run import require

DATA=HERE/"data"
FIELDS=run.FIELDS
MODES=run.MODES
HEADER=run.HEADER
PRE=parent.run.ref.SPEC[:24]+[("third",i) for i in range(1,5)]
FULL=PRE+[("third",i) for i in range(5,9)]
STATS=["ticks","decisions","births","paid","native_mutations","checked_copies",
       "eligible_age","unequal_readings","altered","available","different_age","older_scores"]
ENTRY_DIGEST="ec6e6cb5edac671d988a19b9c029253dd36c8be62eacd6b11ea59ae0c53f49c5"


def reference():
    data=parent.HERE/"data"
    rows=[]
    for i in range(3):
        part=parent.ref.reader((data/f"windows_{i}.csv").read_bytes(),parent.HEADER)
        for row in part:
            if int(row[parent.HEADER.index("seed")])==run.SEED and (
                    row[1]=="source" or row[:2]==[str(run.FIELD),"all"]):
                rows.append(row)
    entry=[x for x in parent.read(data/"episodes.csv")
           if (int(x["seed"]),int(x["field"]),x["subset"])==(run.SEED,run.FIELD,"all")]
    require(len(rows)==28 and len(entry)==1 and entry[0]["sha256"]==ENTRY_DIGEST
            and int(entry[0]["live"])==337,"wrong parent")
    source=[x["sha256"] for x in parent.read(run.base.DATA/"states.csv")
            if int(x["seed"])==run.SEED and x["phase"]=="source"]
    require(len(source)==1,"source frame")
    return rows,{"source":source[0],"entry":ENTRY_DIGEST}


def previous(r):
    # All continuation rows retain the C-to-B partition measured on that arm
    # immediately before the extra edit. Match its schema including the original keys.
    return [r[0],"source" if r[HEADER.index("phase")]=="source" else "all",
            r[2],*r[3+len(run.EXTRA):]]


def check_exposure(variant,r,obs):
    x=dict(zip(run.EXTRA,map(int,r[3:3+len(run.EXTRA)]),strict=True))
    require(min(x.values())>=0,"negative age observation")
    require(x["older_scores"]<=x["different_age"]<=x["available"]<=obs["eligible_age"]
            and (6 if variant==1 else 4)*x["available"]<=obs["exposure"]
            and (variant or not x["available"]),"age eligibility")
    if variant:
        require(not x["samples"],"probe outside baseline")
    else:
        start=obs["start"]
        times=sum(tick%19==7 for tick in range(start,start+obs["ticks"]))
        require(times<=x["samples"]<=min(obs["decisions"],512*times),"probe schedule")
    for mode in MODES[1:]:
        scores,actions,gather,rest=[x[mode+"_"+s] for s in ("scores","choices","gather","rest")]
        require(gather+rest<=actions<=scores<=x["samples"],"probe accounting")
    obs.update(x)


def validate_entry(rows,expected):
    require(len(rows)==28 and [previous(r) for r in rows]==expected,"development or entry drift")
    require(all(int(r[1])==-1 and not any(map(int,r[3:3+len(run.EXTRA)]))
                for r in rows),"premature older substitution")
    t=parent.long_analysis.validate(run.SEED,"S2400",[parent.strip(r) for r in expected],
                                    study=parent.measure,spec=PRE)
    for i,r in enumerate(expected[24:],1):
        parent.check_delta(r,"all",t["third",i])
    require(t["third",4]["active"]==337,"entry size")
    return t


def check_branch(rows,field,variant,prior):
    require(len(rows)==4 and all(len(r)==len(HEADER) and r[:2]==[str(field),str(variant)]
                                 for r in rows),"continuation labels")
    lifted=[previous(r) for r in rows]
    t=parent.long_analysis.validate(run.SEED,"S2400",[parent.strip(r) for r in prior+lifted],
                                    study=parent.measure,spec=FULL)
    values=[t["third",j] for j in range(5,9)]
    for row,r,obs in zip(rows,lifted,values,strict=True):
        parent.check_delta(r,"all",obs)
        check_exposure(variant,row,obs)
    return values


def final_state(blob,observation,entry,births,mutations):
    h=unpack_from("<19Q",blob)
    require(h[1]==h[5]==86400 and h[13]==run.SEED and h[4]==0 and h[2]==257+births and
            h[10]==h[15]==births and h[11]==h[17]==mutations and h[12]==h[18]==16*births and
            h[3]+h[16]==256+births and h[3]==observation["active"],"terminal lifecycle")
    agents=trace.snapshot(blob)
    width=deep=0
    for copies,state,age,readings in agents.values():
        require(set(copies)<=entry,"novel strand after freeze")
        graph=trace.express([trace.Material(w,dict(zip(trace.layout(w),v,strict=True)),{}) for w,v in copies])
        require(len(readings)==min(age,6) and trace.reconstruct(graph,len(state),readings)==state,
                "genuine terminal memory")
        width+=len(state)
        deep+=cohort.deep(graph,len(state))
    require(len(agents)==h[3] and width==observation["power"] and deep==observation["deep"],
            "terminal census")


def rows_at(folder):
    digest=sha256((folder/"prefix").read_bytes()).hexdigest()
    with (folder/"windows").open(newline="") as src:
        rows=[[*r[:2],digest,*r[2:]] for r in csv.reader(src)]
    require(all(len(r)==len(HEADER) for r in rows),"raw width")
    return rows


def raw_tables(root,groups):
    require({p.name for p in root.iterdir()}=={str(g[0]) for g in groups},"worker inventory")
    rows=[]
    frames={}
    for group in groups:
        path=root/str(group[0])
        batch=rows_at(path)
        require(len(batch)==28+20*len(group),"raw row count")
        if not rows:
            rows.extend(batch[:28])
        require(rows[:28]==batch[:28],"different prehistory")
        rows.extend(batch[28:])
        names={"prefix","windows","receipts"}
        sizes=[]
        for key in ["source","entry",*(f"{f}.{i}" for f in group for i in range(5))]:
            blob=path/("prefix."+key)
            if blob.exists():
                data=blob.read_bytes()
                require(key not in frames or frames[key]==data,"different repeated frame")
                frames[key]=data
                names.add(blob.name)
                sizes.append(len(data))
        require({p.name for p in path.iterdir()}==names and
                (path/"receipts").read_text()=="".join(f"{n} {n}\n" for n in sizes),"receipt")
    return rows,frames


def aggregate(field,variant,values,baseline):
    name=MODES[variant]
    stats={k:sum(v[k] for v in values) for k in STATS}
    diverged=changes=0
    for i,(a,b) in enumerate(zip(values,baseline,strict=True),1):
        changes+=a["older_scores"]
        if not diverged and any(a[k]!=b[k] for k in a if k not in run.EXTRA):
            require(changes,"divergence before any older score change")
            diverged=i
    return dict(field=field,branch=name,live=values[-1]["active"],first_difference=diverged,**stats)


def rebuild(rows,frames=None,stored=None):
    expected,digests=reference()
    require(len(rows)==108 and all(len(row)==len(HEADER) for row in rows),"observation count")
    pre=validate_entry(rows[:28],expected)
    births=sum(v["births"] for v in pre.values())
    mutations=sum(v["native_mutations"] for v in pre.values())
    if frames is not None:
        for phase,label,n in (("source","source",24),("entry","third",4)):
            data=frames.pop(phase)
            require(sha256(data).hexdigest()==digests[phase],"previous frame mismatch")
            count=births if phase=="entry" else sum(pre["source",i]["births"] for i in range(1,25))
            material=set(parent.frames.details(data,run.SEED,phase,pre[label,n],count,mutations))
            if phase=="source":
                source=material
            else:
                require(material<=source and len(material)==1,"wrong selected population")
    episodes,probes=[],[]
    for i,field in enumerate(FIELDS):
        for j,mode in enumerate(MODES):
            pos=28+20*i+4*j
            values=check_branch(rows[pos:pos+4],field,j,expected)
            if not j:
                baseline=values
                for target in MODES[1:]:
                    def count(k):
                        return sum(v[k] for v in baseline)
                    probes.append(dict(field=field,target=target,samples=count("samples"),
                            **{k:count(target+"_"+k) for k in ("scores","choices","gather","rest")}))
            entry=aggregate(field,j,values,baseline)
            key=f"{field}.{j}"
            if frames is not None:
                require((key in frames)==bool(entry["live"]),"unexpected or missing terminal frame")
                digest=""
                if entry["live"]:
                    data=frames.pop(key)
                    final_state(data,values[-1],material,births+entry["births"],mutations)
                    digest=sha256(data).hexdigest()
            else:
                digest=stored[field,mode]
            require(bool(re.fullmatch("[a-f0-9]{64}",digest)) if entry["live"] else digest=="",
                    "terminal digest")
            if not j:
                unedited=digest
            elif not entry["older_scores"]:
                require(digest==unedited,"frame drift without changed score")
            episodes.append(dict(**entry,sha256=digest))
    require(not frames,"extra frames")
    results=[dict(field=f,**{v["branch"]:v["live"] for v in episodes if v["field"]==f}) for f in FIELDS]
    tables={"windows.csv":parent.ref.audit.encode(HEADER,rows),"episodes.csv":parent.ref.render(episodes),
            "probes.csv":parent.ref.render(probes),"outcomes.csv":parent.ref.render(results)}
    receipt=dict(source=digests["source"],entry=ENTRY_DIGEST,
                 records={n:sha256(data).hexdigest() for n,data in tables.items()})
    tables["records.json"]=(json.dumps(receipt,indent=2)+"\n").encode()
    return tables


def verify(data,raw=None,alt=None,write=False):
    if raw:
        rows,frames=raw_tables(raw,run.groups(False))
        alternate,checked=raw_tables(alt,run.groups(True))
        require(alternate==rows[:48],"alternate observation mismatch")
        require(checked=={k:v for k,v in frames.items() if k in ("source","entry")
                          or k.startswith(str(run.FIELD)+".")},"alternate state mismatch")
        tables=rebuild(rows,frames=frames)
    else:
        rows=list(parent.ref.reader((data/"windows.csv").read_bytes(),HEADER))
        stored={(int(r["field"]),r["branch"]):r["sha256"] for r in parent.read(data/"episodes.csv")}
        tables=rebuild(rows,stored=stored)
    if write:
        data.mkdir()
        for name,blob in tables.items():
            (data/name).write_bytes(blob)
    require({p.name for p in data.iterdir()}==set(tables) and
            all((data/n).read_bytes()==v for n,v in tables.items()),"evidence mismatch")
    print("Checked the original 28 windows, all 20 continuations and paired probes.")
    if raw:
        print("Matched the prior frames, terminal checks and alternate replay on the same field.")
    print(tables["outcomes.csv"].decode(),end="")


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
