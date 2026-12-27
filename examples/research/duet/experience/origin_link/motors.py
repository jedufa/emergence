"""Mask the third reading only for selected groups of memory outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import run as r, follow, long_analysis
from examples.research.duet.experience.origin_link import cohort, trace as t, run
from examples.research.duet.experience.origin_link.allocate import SEEDS
from examples.research.duet.experience.origin_link.trace import require,write

KEYS=[4280000031,4280012060]
MODES=(0,1,2,4,6,7,8,15)
HEADER=["field","mask","prior","second","sum","other",*follow.HEADER[1:]]
PATTERNS=((0,-1,1,0,0,0),(1,-2,1,0,0,0),(-1,0,1,0,0,0))


def customize(cu,level,opening,alt):
    run.customize(cu,level,opening,alt)
    path=opening/"long.cpp"
    src=r.replace(path,path.read_text(),"        test.replace=3;","        test.replace=0;")
    path.write_text(src)
    path=opening.parent/"growth/field.hpp"
    anchor="            adjust_constant(w.row,j,constant,dest);"
    src=r.replace(path,path.read_text(),anchor,"""            if constexpr (requires { observer.combine(z,j,dest,q); })
                observer.combine(z,j,dest,q);
"""+anchor)
    path.write_text(src)


def launch(root,jobs):
    root.mkdir(parents=True)
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=r.build(Path(work),source=run.HERE/"motors.cpp",customize=customize)
        def task(s):
            path=root/str(s)
            path.mkdir()
            with (path/"panel.csv").open("x",newline="") as out:
                csv.writer(out,lineterminator="\n").writerow(HEADER)
                out.flush()
                prefix=Path(work)/str(s)
                subprocess.run([exe,prefix],input=f"{s}\n",text=True,stdout=out,check=True)
                (path/"prefix.sha256").write_text(sha256(prefix.read_bytes()).hexdigest()+"\n")
            print(s,round(time.monotonic()-start,1),flush=True)
        list(pool.map(task,SEEDS))


def labels(g):
    # Decompose the graph independently via six impulse histories, without clipping.
    n=sum(name[0]=="input" for name in g)
    h=[[0]*n for _ in range(6)]
    for lag in range(6):
        for i in range(n):
            h[lag][i]=(t.sign(g["input",i]) if lag==0 else
                     sum(t.sign(g["edge",i,j])*h[lag-1][j] for j in range(i)))
    result=set()
    for i in range(n):
        v=t.sign(g["motor",i,0]-g["motor",i,5])
        key=tuple(row[i]*v for row in h)
        result.add(PATTERNS.index(key) if key in PATTERNS else 3)
    return result


def census(source):
    counts=[0]*4
    for pair,_,_,_ in t.snapshot(zlib.decompress(source.read_bytes())).values():
        g=t.express([t.Material(w,dict(zip(t.layout(w),v,strict=True)),{}) for w,v in pair])
        for i in labels(g):
            counts[i]+=1
    return counts


def analyze(panel,cases,root,out):
    expected={}
    with panel.open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==follow.HEADER,"input labels")
        for key in cohort.KEYS:
            rows=[next(reader,[]) for _ in follow.SPEC]
            if key[0] in SEEDS and key[1]=="S2400":
                long_analysis.validate(*key,rows)
                expected[key[0]]=rows
        require(not next(reader,None),"trailing observations")
    data=[]
    for seed in SEEDS:
        path=root/str(seed)
        fork=census(cases/f"{seed}_S2400/source.z")
        base=expected[seed]
        prefix=base[0][0]
        require((path/"prefix.sha256").read_text()==prefix+"\n","prefix mismatch")
        with (path/"panel.csv").open(newline="") as src:
            reader=csv.reader(src)
            require(next(reader,None)==HEADER,"output labels")
            require([next(reader,None) for _ in range(24)]==
                    [[str(seed),"-1","0","0","0","0",*r[1:]] for r in base[:24]],"wrong source")
            for field in [seed,*KEYS]:
                intact=None
                for mode in MODES:
                    block=[next(reader,[]) for _ in range(4)]
                    require(all(row[:6]==list(map(str,[field,mode,*fork])) for row in block),"mask census")
                    branch=[[prefix,*row[6:]] for row in block]
                    if field==seed and mode in (0,15):
                        start=32 if mode==0 else 28
                        require(branch==base[start:start+4],"original outcome mismatch")
                    phase="third" if mode else "hard"
                    spec=follow.SOLO[:24]+[(phase,i) for i in range(1,5)]
                    q=long_analysis.validate(seed,"S2400",base[:24]+branch,spec=spec)
                    def total(k):
                        return sum(q[phase,i][k] for i in range(1,5))
                    end=q[phase,4]["active"]
                    episode=dict(seed=seed,field=field,mask=mode,prior=fork[0],second=fork[1],
                        two_step=fork[2],other=fork[3],ticks=total("ticks"),births=total("births"),
                        decisions=total("decisions"),changed=total("altered"),alive=int(end>0),end=end)
                    if not mode:
                        intact=episode
                    elif not episode["changed"]:
                        require(dict(episode,mask=0)==intact,"sham changed population")
                    data.append(episode)
            require(next(reader,None) is None,"trailing branches")
    out.mkdir(parents=True)
    write(out/"episodes.csv",data)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("cases",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=2)
    args=cli.parse_args()
    launch(args.out,args.jobs)
    analyze(args.panel,args.cases,args.out,args.out/"res")
