"""Expose each intact population to four persistence schedules. Retain the same observer."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin_link import allocate as a
from examples.research.duet.experience.origin_link.trace import require, write

PERIODS=(2,1,3,0)
BINS=["streams",*a.BINS]
HEADER=["streams",*a.HEADER]


def customize(cu,level,opening,alt):
    a.customize(cu,level,opening,alt)
    replace=a.run.r.replace
    field=opening.parent/"growth/field.hpp"
    data=field.read_text()
    data=replace(field,data,"struct Habitat {","inline int streams=2;\nstruct Habitat {")
    data=replace(field,data,"            const auto phase=unsigned(tick%delay);","""            assert(delay==2 && streams>=0 && streams<=3);
            if (!streams)
                return int(counter_rng32({seed,1u},0x71d2ebu,site,tick,0)&1023u)<risk;
            const auto phase=unsigned(tick%streams);""")
    data=replace(field,data,"(tick/delay+offset)/8","(tick/streams+offset)/8")
    field.write_text(data)
    cpp=opening.parent/"origin_link/assignment.cpp"
    src=cpp.read_text()
    src=replace(cpp,src,"std::cout<<field_seed<<','","std::cout<<streams<<','<<field_seed<<','")
    src=replace(cpp,src,'std::cout<<seed<<",-1,";', 'std::cout<<-1<<\',\'<<seed<<",-1,";')
    src=replace(cpp,src,"for (int i=-1;i<6;++i) {",
                "for (int d:{2,1,3,0}) for (int i=0;i<6;++i) {\n        streams=d;")
    src=replace(cpp,src,"        branch(seed,field_seed,true,*z,w,out);","")
    src=replace(cpp,src,"p.save(out,seed,field_seed);","p.save(out,seed,field_seed,streams);")
    cpp.write_text(src)
    hpp=cpp.with_suffix(".hpp")
    src=replace(hpp,hpp.read_text(),"unsigned seed,unsigned field)","unsigned seed,unsigned field,int streams)")
    src=replace(hpp,src,'"%u,%u,%d,%d",seed','"%d,%u,%u,%d,%d",streams,seed')
    hpp.write_text(src)


def launch(root):
    root.mkdir(parents=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        exe=a.run.r.build(tmp,source=a.run.HERE/"assignment.cpp",customize=customize)
        with (root/"bins.csv").open("x",newline="") as out:
            csv.writer(out,lineterminator="\n").writerow(BINS)
        with (root/"panel.csv").open("x",newline="") as out,(root/"prefix.csv").open("x") as prefixes:
            csv.writer(out,lineterminator="\n").writerow(HEADER)
            print("seed,prefix",file=prefixes)
            out.flush()
            for s in a.SEEDS:
                subprocess.run([exe,tmp/"prefix",root/"bins.csv"],input=f"{s}\n",
                               text=True,stdout=out,check=True)
                print(s,sha256((tmp/"prefix").read_bytes()).hexdigest(),sep=",",file=prefixes,flush=True)
                print(s,round(time.monotonic()-start,1),flush=True)


def read(path,header):
    with path.open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==header,"invalid "+path.name+" labels")
        rows=list(reader)
        require(all(len(r)==len(header) for r in rows),"short record")
        return rows


def analyze(panel,assignment,root,out):
    expected=a.cohort.inputs(panel)
    require((root/"prefix.csv").read_bytes()==(assignment/"prefix.csv").read_bytes(),"early mismatch")
    old=read(assignment/"panel.csv",a.HEADER)
    intact=[r for r in old if r[1]=="0" and int(r[0]) in a.FIELDS]
    intact_bins=[r for r in read(assignment/"bins.csv",a.BINS)
                 if r[2]=="0" and int(r[1]) in a.FIELDS]
    new=read(root/"panel.csv",HEADER)
    bins=read(root/"bins.csv",BINS)
    require([r[1:] for r in new if r[0]=="2"]==intact and
            [r[1:] for r in bins if r[0]=="2"]==intact_bins,"two-stream replication")
    groups={}
    for raw in bins:
        r=dict(zip(a.BINS,map(int,raw[1:]),strict=True))
        groups.setdefault((r["seed"],int(raw[0]),r["field"]),[]).append(r)
    reader=iter(new)
    results=[]
    for seed in a.SEEDS:
        original=expected[seed,"S2400"][2]
        require([next(reader,None) for _ in range(24)]==
                [["-1",str(seed),"-1",*r[1:]] for r in original[:24]],"mild history mismatch")
        for d in PERIODS:
            for field in a.FIELDS:
                block=[next(reader,[]) for _ in range(4)]
                require(all(r[:3]==[str(d),str(field),"0"] for r in block),"changed calendar")
                branch=[[original[0][0],*r[3:]] for r in block]
                tab=a.long_analysis.validate(seed,"S2400",original[:24]+branch,solo=True)
                r=a.validate_bins(groups.pop((seed,d,field)),(seed,field,0))
                def total(k):
                    return sum(tab["hard",i][k] for i in range(1,5))
                last=tab["hard",4]
                require(r["decisions"]==total("decisions") and r["bad_after"]<=total("bad")
                        and r["gathers"]<=total("gathers"),"incompatible intake")
                results.append(dict(seed=seed,streams=d,field=field,alive=int(last["active"]>0),
                    end=last["active"],ticks=total("ticks"),births=total("births"),
                    net=total("earned")-total("lost"),**r))
    require(not groups and next(reader,None) is None,"trailing comparison")
    summary=[]
    for s in a.SEEDS:
        for d in PERIODS:
            rows=[r for r in results if r["seed"]==s and r["streams"]==d]
            used=[r for r in rows if r["gathers"]]
            gathers=sum(r["gathers"] for r in rows)
            gains=sum(r["excess"] for r in rows)
            summary.append(dict(seed=s,streams=d,alive=sum(r["alive"] for r in rows),
                available=len(used),positive=sum(r["excess"]>0 for r in used),
                mixed=sum(r["mixed"] for r in rows),gathers=gathers,excess=float(gains),
                per_gather=float(gains/gathers) if used else None))
    out.mkdir(parents=True)
    write(out/"episodes.csv",results)
    write(out/"summary.csv",summary)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("assignment",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    launch(args.out)
    analyze(args.panel,args.assignment,args.out,args.out/"res")
