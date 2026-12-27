"""Intervene only on recent-change outputs of agents also carrying C-A."""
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

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.filters import analyze as a, fields
from examples.research.duet.experience.opening import follow, long_analysis, run
from examples.research.duet.experience.origin_link import motors
from examples.research.duet.experience.origin_link.trace import require, write

RANKS={6:4086305674,7:4082144908}
MODES=("intact","neutral","reverse")
META="field mode gap with_rise with_fall joint exposed targets residual source_sha256".split()
HEADER=[*META,*follow.HEADER]


def customize(cu,level,opening,alt):
    motors.customize(cu,level,opening,alt)
    path=opening/"long.cpp"
    path.write_text(run.replace(path,path.read_text(),"    m.emit();","""
    if constexpr (requires { w.exposed; })
        std::cout<<w.exposed<<','<<w.targets<<','<<w.residual<<',';
    else std::cout<<"0,0,0,";
    m.emit();"""))


def launch(root,jobs):
    require(jobs>=1,"invalid worker count")
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        tmp=Path(work)
        exe=run.build(tmp,source=HERE/"vote.cpp",customize=customize)
        def one(seed):
            prefix,source=tmp/str(seed),tmp/f"{seed}.source"
            result=subprocess.run([exe,prefix,source],input=f"{seed}\n",text=True,
                                  stdout=subprocess.PIPE,check=True)
            head=[sha256(path.read_bytes()).hexdigest() for path in (source,prefix)]
            rows=[[*r[:9],*head,*r[9:]] for r in csv.reader(result.stdout.splitlines())]
            require(len(rows)==24+4*len(MODES)*(1+len(fields.FIELDS)),"incomplete study")
            print(seed,len(rows),round(time.monotonic()-start,1),flush=True)
            return rows
        rows=list(pool.map(one,RANKS.values()))
        root.mkdir(parents=True)
        with (root/"panel.csv").open("x",newline="") as out:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(HEADER)
            for block in rows:
                writer.writerows(block)


def classify(raw):
    gap=rise=fall=joint=0
    for pair,h,age,history in a.t.snapshot(raw).values():
        g=a.t.express([a.t.Material(n,dict(zip(a.t.layout(n),v,strict=True)),{}) for n,v in pair])
        units=a.unroll(g,len(h),history)
        require(tuple(u.actual for u in units)==h,"source hidden state")
        patterns={u.oriented for u in units if u.gain}
        if a.GAP in patterns:
            gap+=1
            r=a.RISE in patterns
            f=a.reverse(a.RISE) in patterns
            rise+=r
            fall+=f
            joint+=r or f
    return gap,rise,fall,joint


def controls(root):
    # Reuse the frozen alternative-field study's driver records, including failed worlds.
    prior=root.parent/"fields"
    with (prior/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==fields.HEADER,"control header")
        for case,base,digest in fields.reference(prior):
            rank,seed=case["rank"],case["seed"]
            block=[next(reader,[]) for _ in range(len(base)+len(fields.EXTRA))]
            if rank not in RANKS:
                continue
            require(seed==RANKS[rank],"different rank")
            # Verify replays and every new-field branch in the old panel.
            list(fields.histories(iter(block),case,base,digest))
            raw=zlib.decompress((root.parent.parent/"origin_link/forecast/snapshots"/f"{seed}.source.z").read_bytes())
            require(sha256(raw).hexdigest()==digest,"source digest")
            actual={seed:base[-4:]}
            for i,key in enumerate(fields.FIELDS):
                first=len(base)+8*i
                actual[key]=[r[2:] for r in block[first:first+4]]
            yield rank,seed,base[:24],digest,classify(raw),actual
        require(next(reader,None) is None,"trailing controls")


def counters(block,table,mode):
    phase="third" if mode else "hard"
    exposed=targets=residual=altered=0
    for i,r in enumerate(block,1):
        v=table[phase,i]
        e,t,z=map(int,r[6:9])
        require(0<=v["altered"]<=e<=v["decisions"] and e<=t<=5*e and
                0<=z<=t and (mode==1 or not z),"exposure accounting")
        exposed+=e
        targets+=t
        residual+=z
        altered+=v["altered"]
    return dict(exposed=exposed,targets=targets,residual=residual,altered=altered)


def episodes(reader,rank,seed,source,digest,counts,actual):
    expected=[[str(seed),"-1",*(["0"]*7),digest,*r] for r in source]
    require([next(reader,None) for _ in source]==expected,"source replay")
    for key in (seed,*fields.FIELDS):
        intact=None
        for mode,label in enumerate(MODES):
            block=[next(reader,[]) for _ in range(4)]
            require(all(r[:6]==list(map(str,[key,mode,*counts])) and r[9:10]==[digest] for r in block),
                    "wrong field, treatment, classification or digest")
            phase="third" if mode else "hard"
            spec=follow.SPEC[:24]+[(phase,i) for i in range(1,5)]
            rows=[r[len(META):] for r in block]
            table=long_analysis.validate(seed,"S2400",source+rows,spec=spec)
            stats=counters(block,table,mode)
            if not mode:
                require(rows==actual[key],"intact trajectory changed")
                intact=table
                first=0
            else:
                first=fields.compare({**intact,**table})["first_different"]
            totals={k:sum(table[phase,i][k] for i in range(1,5)) for k in ("ticks","decisions","births")}
            end=table[phase,4]["active"]
            yield dict(rank=rank,seed=seed,field=key,original=int(key==seed),mode=label,
                       gap=counts[0],with_rise=counts[1],with_fall=counts[2],joint=counts[3],
                       **stats,first_different=first,**totals,end=end,alive=int(end>0),
                       failure_at=None if end else 57600+totals["ticks"])


def analyze(root,out):
    records=[]
    with (root/"panel.csv").open(newline="") as src:
        reader=csv.reader(src)
        require(next(reader,None)==HEADER,"unexpected treatment header")
        for args in controls(root):
            records.extend(episodes(reader,*args))
        require(next(reader,None) is None and len(records)==54,"missing or extra treatment")
    groups=[]
    for rank in RANKS:
        for mode in MODES:
            rows=[r for r in records if r["rank"]==rank and r["mode"]==mode]
            require(len(rows)==9 and rows[0]["original"]==1,"field set")
            groups.append(dict(rank=rank,mode=mode,original=rows[0]["alive"],
                               other=sum(r["alive"] for r in rows[1:]),
                               **{k:sum(r[k] for r in rows) for k in
                                  ("ticks","decisions","births","exposed","targets","residual","altered")}))
    out.mkdir(parents=True)
    write(out/"episodes.csv",records)
    write(out/"groups.csv",groups)


def verify(root):
    with tempfile.TemporaryDirectory() as work:
        result=Path(work)/"res"
        analyze(root,result)
        stored=root/"res"
        require({p.name for p in result.iterdir()}=={p.name for p in stored.iterdir()},"vote tables")
        for path in result.iterdir():
            require(path.read_bytes()==(stored/path.name).read_bytes(),"changed vote "+path.name)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="vote directory beside filters/fields")
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if args.verify:
        verify(args.root)
    else:
        launch(args.root,args.jobs)
        analyze(args.root,args.root/"res")
