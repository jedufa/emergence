"""Reassign proposed actions among agents responding to the older reading."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import run as r, follow, long_analysis
from examples.research.duet.experience.origin_link import allocate as a, validation
from examples.research.duet.experience.origin_link.trace import require,write

HERE=Path(__file__).resolve().parent
FIELDS=[4290000011,4290013054]
# Aligned in the original allocation ledger meant wiring matches. For this
# experiment that column counts age and width candidates before the choice test.
BINS=["candidates" if k=="aligned" else k for k in a.BINS]


def customize(cu,level,opening,alt):
    folder=opening.parent/"origin_link"
    cpp=folder/"assignment.cpp"
    src=cpp.read_text()
    start=src.index("        for (int j=0;j<kCapacity;++j)")
    stop=src.index("\n    }\n    void after(",start)
    src=src[:start]+(folder/"behavior.hpp").read_text()+src[stop:]
    src=r.replace(cpp,src,"i<6;++i","i<2;++i")
    src=r.replace(cpp,src,"4260000011u+11789u","4290000011u+13043u")
    cpp.write_text(src)
    hpp=folder/"assignment.hpp"
    hpp.write_text(r.replace(hpp,hpp.read_text(),"int votes[7]{},group{},intake{},value{},observed{};",
                             "int delta[2][7]{},group{},intake{},value{};"))
    # allocate.customize reads exchange.hpp from the original directory.
    a.customize(cu,level,opening,alt)
    src=cu.read_text()
    src=r.replace(cu,src,"(direction-m.observed)*m.votes[a]",
                  "(direction ? m.delta[direction>0][a] : 0)")
    src=r.replace(cu,src,"choice(m.observed)==actions[j]","choice(0)==actions[j]")
    src=r.replace(cu,src,"m.group=32*sex+8*","m.group+=32*sex+8*")
    cu.write_text(src)


def origins(panel,is_new):
    seeds=validation.SEEDS if is_new else follow.SEEDS
    arms=(validation.ARM,) if is_new else follow.ARMS
    selected={}
    with panel.open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==follow.HEADER,"panel header")
        for s in seeds:
            for arm in arms:
                rows=[next(reader,[]) for _ in follow.SPEC]
                if arm!="S2400":
                    continue
                q=long_analysis.validate(s,arm,rows)
                if q["hard",4]["active"]:
                    original=[row for slot,row in zip(follow.SPEC,rows,strict=True) if slot in follow.SOLO]
                    selected[s,arm]=(True,None,original)
        require(next(reader,None) is None,"trailing panel")
    if not is_new:
        require(tuple(s for s,_ in selected)==a.SEEDS,"original winners")
    return selected


def launch(sources,out,jobs):
    start=time.monotonic()
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        tmp=Path(work)
        exe=r.build(tmp,source=HERE/"assignment.cpp",customize=customize)
        def task(key):
            s,_=key
            path=out/str(s)
            path.mkdir()
            with (path/"bins.csv").open("x",newline="") as f:
                csv.writer(f,lineterminator="\n").writerow(BINS)
            prefix=tmp/str(s)
            with (path/"panel.csv").open("x",newline="") as f:
                csv.writer(f,lineterminator="\n").writerow(a.HEADER)
                f.flush()
                subprocess.run([exe,prefix,path/"bins.csv"],input=f"{s}\n",text=True,stdout=f,check=True)
            with (path/"prefix.csv").open("x",newline="") as f:
                csv.writer(f,lineterminator="\n").writerows([["seed","prefix"],[s,sha256(prefix.read_bytes()).hexdigest()]])
            print(s,round(time.monotonic()-start,1),flush=True)
        list(pool.map(task,sources))


def analyze(sources,root,out):
    require({d.name for d in root.iterdir() if d.name!="res"}=={str(s) for s,_ in sources},
            "incomplete behavior runs")
    records={"pairs":[],"groups":[]}
    with tempfile.TemporaryDirectory() as work:
        for s,_ in sources:
            tmp=Path(work)/str(s)
            a.analyze(None,root/str(s),tmp,sources=sources,seeds=(s,),fields=FIELDS,labels=BINS)
            for k,rows in records.items():
                with (tmp/(k+".csv")).open(newline="") as f:
                    for row in csv.DictReader(f):
                        rows.append({("candidates" if col=="aligned" else col):v for col,v in row.items()})
    out.mkdir(parents=True)
    (out/"n.txt").write_text(str(len(sources))+"\n")
    for k,rows in records.items():
        if rows:
            write(out/(k+".csv"),rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--new",action="store_true",help="use the validation panel")
    cli.add_argument("--jobs",type=int,default=2)
    args=cli.parse_args()
    sources=origins(args.panel,args.new)
    launch(sources,args.out,args.jobs)
    analyze(sources,args.out,args.out/"res")
