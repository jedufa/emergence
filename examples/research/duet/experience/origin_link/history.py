"""Former edits removed in individual newborns. Every run starts at the same seed."""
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
from examples.research.duet.experience.origin_link.run import HERE, SEED, follow, r, require
from examples.research.duet.experience.opening import long_analysis
from examples.research.duet.experience.upkeep.analyze import write

MODES=("intact","sensor","rest","edge_1_2","edge_0_1","edge_0_2","movement","both")
STEPS=(0,22551,34502,35370,40203,44180,44180,44180)
HEADER=["mode","hits","detectors","aligned",*follow.HEADER]


def customize(cu,level,opening,alt):
    path=opening/"long.cpp"
    src=path.read_text()
    include='#include "../origin_link/history.hpp"'
    if alt:
        include="#define COPY_PARENT_ALLELE\n"+include
    src=r.replace(path,src,"using Roots =",include+"\nusing Roots =")
    src=r.replace(path,src,"        Watch::birth(z,j,e,key);",
                  "        withdrawn::intervene(z,j,e,key);\n        Watch::birth(z,j,e,key);")
    src=r.replace(path,src,"    m.emit();","    withdrawn::count(z);\n    m.emit();")
    src,marker,_=src.partition("int main(int argc,char** argv)")
    require(marker and "w.roots(z);" in src,"long driver boundary")
    path.write_text(src+marker+""" {
    unsigned seed;
    std::string arm;
    if (argc!=2 || !(std::cin>>seed>>arm>>gate::duration>>withdrawn::mode)
        || seed!=4130827752u || arm!="pool128" || gate::duration!=2400
        || withdrawn::mode<0 || withdrawn::mode>7) return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    LongWatch w(argv[1],nullptr);
    w.pool=true;
    for (int i=1;i<=24;++i) window(seed,arm,*z,w,env,"source",i,nullptr);
    w.pool=false;
    for (int i=1;i<=4;++i) window(seed,arm,*z,w,env,"hard",i,nullptr);
    return std::cout.flush() ? 0 : 1;
}
""")


def validate(mode,rows,baseline):
    required=1+(mode==7) if mode else 0
    require(len(rows)==28 and all(len(row)==len(HEADER) for row in rows),"mode length")
    native=[r[4:] for r in rows]
    table=long_analysis.validate(SEED,"S2400",native,solo=True)
    require(native[0][0]==baseline[0][0],"early trajectory")
    first=""
    for j,(row,slot) in enumerate(zip(rows,follow.SOLO,strict=True)):
        m,hits,detectors,aligned=map(int,row[:4])
        v=table[slot]
        done=v["start"]+v["ticks"]
        require(m==mode and hits==required*int(done>=STEPS[mode]) and
                0<=aligned<=detectors<=v["deep"],"withdrawal count or detector")
        if native[j]!=baseline[j]:
            require(mode and done>=STEPS[mode],"unexpected pre-edit divergence")
            if not first:
                first=done
        if not mode and j in (23,27):
            require(aligned==detectors==(217 if j==23 else 488),"detector audit")
    require(int(rows[-1][1])==required,"missing edit")
    q=table["hard",4]
    return dict(mode=MODES[mode],step=STEPS[mode],withdrawn=required,first_changed_window_end=first,
                at_risk=table["source",24]["active"],compared=int(rows[23][2]),
                aligned=int(rows[23][3]),end=q["active"],compared_end=int(rows[-1][2]),
                aligned_end=int(rows[-1][3]),births=sum(v["births"] for v in table.values()),
                last=q["start"]+q["ticks"])


def original(shared):
    with (shared/"path.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==follow.HEADER,"shared replay header")
        rows=list(reader)
    spec=HERE.parent/"opening/shared.json"
    import json
    require(sha256((shared/"path.csv").read_bytes()).hexdigest()==
            json.loads(spec.read_text())["files"]["path.csv"],"shared replay changed")
    return rows


def one(exe,mode,baseline,prefix):
    command=f"{SEED} pool128 2400 {mode}\n"
    p=subprocess.run([exe,prefix],input=command,text=True,capture_output=True)
    if p.returncode:
        raise RuntimeError(f"{mode}: {p.stderr[-450:]}")
    digest=sha256(prefix.read_bytes()).hexdigest()
    rows=[[*r[:4],digest,*r[4:]] for r in csv.reader(p.stdout.splitlines())]
    validate(mode,rows,baseline)
    return rows


def launch(shared,out):
    base=original(shared)
    out.mkdir(parents=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        for label in ("main","alt"):
            exe=r.build(root,label,r.HERE/"long.cpp",customize=customize)
            with (out/(label+".csv")).open("x",newline="") as src:
                dst=csv.writer(src,lineterminator="\n")
                dst.writerow(HEADER)
                for mode in range(len(MODES)):
                    dst.writerows(one(exe,mode,base,root/"prefix"))
                    src.flush()
                    print(label,mode+1,len(MODES),round(time.monotonic()-start,1),flush=True)


def analyze(shared,raw,out):
    baseline=original(shared)
    require((raw/"main.csv").read_bytes()==(raw/"alt.csv").read_bytes(),"alternate replay mismatch")
    with (raw/"main.csv").open(newline="") as src:
        rows=csv.reader(src)
        require(next(rows,None)==HEADER,"missing historical header")
        data=[validate(m,[next(rows,[]) for _ in follow.SOLO],baseline) for m in range(8)]
        require(next(rows,None) is None,"trailing histories")
    write(out,data)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("shared",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    launch(args.shared,args.out)
    analyze(args.shared,args.out,args.out/"results.csv")
