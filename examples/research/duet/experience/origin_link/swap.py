"""Equal-size swaps with a shared pivot, measured on the same proposed decisions."""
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
from examples.research.duet.experience.origin_link import allocate as a, behavior as b
from examples.research.duet.experience.origin_link.trace import require,write

HERE=Path(__file__).resolve().parent
COUNTS="mode swaps same cross wins losses".split()
SWAPS=["seed",*COUNTS]


def customize(cu,level,opening,alt):
    b.customize(cu,level,opening,alt)
    folder=opening.parent/"origin_link"
    cpp=folder/"assignment.cpp"
    src=cpp.read_text()
    for before,after in (
        ("m.check=true;","m.check=true; m.previous=1+sgn(h.back(2)-h.back(3));"),
        ("bool shuffled,const Arena&","int shuffled,const Arena&"),
        ("p.shuffle=shuffled;","p.mode=shuffled; p.shuffle=bool(shuffled);"),
        ("p.save(out,seed,field_seed);","""p.save(out,seed,field_seed);
    std::cerr<<seed<<','<<p.mode<<','<<p.swaps<<','<<p.same<<','<<p.cross<<','
             <<p.wins<<','<<p.losses<<'\\n';"""),
        ("for (int i=-1;i<2;++i)","for (int i=-1;i<0;++i)"),
        ("branch(seed,field_seed,true,*z,w,out);","""branch(seed,field_seed,1,*z,w,out);
        branch(seed,field_seed,2,*z,w,out);""")):
        src=r.replace(cpp,src,before,after)
    cpp.write_text(src)
    hpp=folder/"assignment.hpp"
    src=r.replace(hpp,hpp.read_text(),"int delta[2][7]","int previous{},delta[2][7]")
    src=r.replace(hpp,src,"bool active=false","long swaps{},same{},cross{},wins{},losses{}; int mode{}; bool active=false")
    src=r.replace(hpp,src,"field,int(shuffle),i","field,mode,i")
    hpp.write_text(src)
    src=cu.read_text()
    anchor="        int net=0,ng=0,potential=0,flips=0;"
    src=r.replace(cu,src,anchor,(folder/"swap.hpp").read_text()+"\n"+anchor)
    src=r.replace(cu,src,"const bool after=p.shuffle ? i-h<gathers : before;",
                  "const bool after=partner>=0 && (j==pivot || j==partner) ? !before : before;")
    src=r.replace(cu,src,"b.after+=after*amount;","b.after+=after*amount; actual+=(int(after)-int(before))*amount;")
    src=r.replace(cu,src,"b.changed+=flips;",
                  "assert(actual==predicted && flips==2*int(partner>=0)); b.changed+=flips;")
    cu.write_text(src)


def source(root):
    sources=b.origins(root.parent/"opening/fresh/panel.csv",False)
    newer=b.origins(root/"validation/panel.csv",True)
    require(len(sources)==4 and len(newer)==7,"incorrect winners")
    return sources | newer


def launch(sources,out,jobs):
    out.mkdir(parents=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        tmp=Path(work)
        exe=r.build(tmp,source=HERE/"assignment.cpp",customize=customize)
        def task(key):
            seed=key[0]
            p=out/str(seed)
            p.mkdir()
            prefix=tmp/str(seed)
            with (p/"bins.csv").open("x",newline="") as f:
                csv.writer(f,lineterminator="\n").writerow(b.BINS)
            with (p/"panel.csv").open("x",newline="") as f,(p/"swaps.csv").open("x",newline="") as err:
                for file,header in ((f,a.HEADER),(err,SWAPS)):
                    csv.writer(file,lineterminator="\n").writerow(header)
                    file.flush()
                proc=subprocess.run([exe,prefix,p/"bins.csv"],input=f"{seed}\n",
                                    text=True,stdout=f,stderr=err)
            require(not proc.returncode,"swap simulator "+str(seed))
            (p/"prefix.sha256").write_text(sha256(prefix.read_bytes()).hexdigest()+"\n")
            print(seed,round(time.monotonic()-start,1),flush=True)
        list(pool.map(task,sources))


def read(p,labels):
    with p.open(newline="") as f:
        reader=csv.reader(f)
        require(next(reader,None)==labels,"wrong header "+p.name)
        rows=list(reader)
    require(all(len(row)==len(labels) for row in rows),"short record")
    return rows


def analyze(root,out):
    sources=source(root)
    results=[]
    for (s,_),(_,_,base) in sources.items():
        name=str(s)
        p=root/"swap"/name
        old=root/("behavior" if s in a.SEEDS else "behavior_new")/name
        require((p/"prefix.sha256").read_text()==base[0][0]+"\n","source mismatch")
        windows=read(p/"panel.csv",a.HEADER)
        bins=read(p/"bins.csv",b.BINS)
        extra=read(p/"swaps.csv",SWAPS)
        require(len(windows)==36 and len(extra)==3 and
                windows[:28]==read(old/"panel.csv",a.HEADER)[:28],"intact rows")
        require(all(row[1]==name and row[2] in ("0","1","2") for row in bins)
                and [row for row in bins if row[2]=="0"]==
                [row for row in read(old/"bins.csv",b.BINS) if row[1:3]==[name,"0"]],"intact groups")
        for mode,summary in enumerate(extra):
            record=dict(zip(SWAPS,map(int,summary),strict=True))
            require(record["seed"]==s and record["mode"]==mode,"mode key")
            block=windows[24+4*mode:28+4*mode]
            require(all(row[:2]==[name,str(mode)] for row in block),"world key")
            data=long_analysis.validate(s,"S2400",base[:24]+[[base[0][0],*row[2:]] for row in block],solo=True)
            selected=[dict(zip(a.BINS,map(int,row),strict=True)) for row in bins if row[2]==str(mode)]
            v=a.validate_bins(selected,(s,s,mode))
            n=record["swaps"]
            delta=record[("same","same","cross")[mode]] if mode else 0
            require(0<=n<=v["mixed"] and 0<=record["wins"] and 0<=record["losses"]
                    and record["wins"]+record["losses"]<=n and
                    v["changed"]==(2*n if mode else 0) and v["after"]-v["before"]==delta and
                    max(abs(record["same"]),abs(record["cross"]))<=14*n and
                    v["decisions"]==sum(data["hard",i]["decisions"] for i in range(1,5)),
                    "equal-size accounting")
            last=data["hard",4]
            results.append(dict(**record,net_difference=record["same"]-record["cross"],
                           mixed=v["mixed"],changed=v["changed"],end=last["active"],
                           ticks=last["start"]+last["ticks"]-57600,alive=int(last["active"]>0)))
    out.mkdir(parents=True)
    write(out/"pairs.csv",results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="origin_link output directory with both behavior records")
    cli.add_argument("--jobs",type=int,default=3)
    args=cli.parse_args()
    launch(source(args.root),args.root/"swap",args.jobs)
    analyze(args.root,args.root/"swap/res")
