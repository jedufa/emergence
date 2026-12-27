"""Identify the first delivered child and the first child on a surviving path."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
from struct import Struct
import subprocess
import sys
import tempfile
import time
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.families.build import build,run
from examples.research.duet.experience.opening import analyze as screen
from examples.research.duet.experience.upkeep.run import require

MODES=("observed","cancel","gap","skip_one","skip_two","single","couple")
COLUMNS=("seed mode child a b step site hits gaps pair_births same_step ticks births deaths end").split()
ENTRY=Struct("<7I")


def eligible(panel):
    cases=screen.read(panel)[0]
    starts=[s for s in run.SEEDS if cases[s,"independent",2400]["alive4800"]]
    require(len(starts)==66 and 4120010332 in starts,"selection")
    with panel.open(newline="") as src:
        reader=csv.reader(src)
        next(reader)
        index=run.HEADER.index("seed")
        data={s:[] for s in starts}
        for row in reader:
            s=int(row[index])
            if s in data and row[index+1]=="independent" and row[run.HEADER.index("duration")]=="2400":
                data[s].append(row)
    return data,cases


def family(tape,seed,record):
    births=[]
    live=[]
    for step,u,a,b,site,x,y in ENTRY.iter_unpack(tape):
        if not step:
            require((a,b,site,x,y)==(0,0,0,0,0) and 256<u<=256+len(births),"end mark")
            live.append(u)
        else:
            require(not live and u>256 and 0<a<b<u and max(x,y)<=5 and min(x,y)>=0 and
                    (x in (0,5) and y in (0,5) if step<=2400 else x==y==0)
                    and site<1024 and step<=4800,"birth record")
            births.append((u,a,b,step,site,x,y))
    require(len(live)==len(set(live))==record["alive4800"]>0 and
            len(births)==record["births"]+record["later_births"],"census")
    births.sort()
    earlier=0
    born=[0]*257
    for j,(u,a,b,step,site,x,y) in enumerate(births,257):
        require(j==u and step>=earlier and 0<step-born[a]<=511 and 0<step-born[b]<=511,
                "generation order")
        earlier=step
        born.append(step)
    require(min(born[u] for u in live)>=4289,"lifespan")
    # Bit i represents a living endpoint. OR prevents counting duplicate
    # paths or counting two parental paths as two independent individuals.
    flags=[0]*len(born)
    for i,u in enumerate(live):
        flags[u]=1<<i
    first=None
    for row in reversed(births):
        u,a,b=row[:3]
        if flags[u]:
            flags[a]|=flags[u]
            flags[b]|=flags[u]
            first=row
    require(first and first[2]<=256 and births[0][2]<=256 and
            births[0][3]==record["first_birth"],"founder targets")
    founders=[str(j) for j in range(1,257) if flags[j]]
    counts=dict(seed=seed,end=len(live),founders=" ".join(founders),roots=len(founders),
                common=sum(mask.bit_count()==len(live) for mask in flags[1:257]),
                represented=sum(bool(v) for v in flags[257:]),births=len(births))
    for name,target in (("first",births[0]),("ancestor",first)):
        for label,n in zip("child a b step site action_a action_b".split(),target,strict=True):
            counts[f"{name}_{label}"]=n
        counts[name+"_reach"]=flags[target[0]].bit_count()
    return counts


def inputs(counts):
    for target in ("first","ancestor"):
        if target=="first" and counts["first_reach"]:
            continue
        row=[counts[target+"_"+k] for k in ("child","a","b","step","site")]
        for m in range(1,5 if target=="first" else 7):
            yield (counts["seed"],m,*row)


def validate(case,row):
    rec=dict(zip(COLUMNS,map(int,row),strict=True))
    s,m,u,x,y,t,site=case
    require(tuple(rec.values())[:7]==case and min(rec.values())>=0,"case mismatch")
    n,end,ticks=rec["births"],rec["end"],rec["ticks"]
    require(rec["hits"]==int(m<=4) and rec["gaps"]==(0,0,1,1,2,0,0)[m] and
            n+256==rec["deaths"]+end and end<=512 and
            0<ticks<=4800 and (ticks==4800 or end==0),"veto or survival ledger")
    require(rec["same_step"]<=1 and rec["same_step"]<=rec["pair_births"]<=n and
            (m>4 or (rec["same_step"]==int(m>=3) and ticks>=t and n>=u-257+int(m>=3))),
            "target not observed as planned")
    return rec


def simulate(exe,seed,rows,record):
    with tempfile.TemporaryDirectory() as work:
        prefix,events=[Path(work)/name for name in ("prefix","events")]
        def one(case):
            p=subprocess.run([exe,prefix,events],input=" ".join(map(str,case))+"\n",
                             text=True,capture_output=True)
            if p.returncode:
                raise RuntimeError(f"{case} failed {p.stderr[-400:]}")
            return list(csv.reader(p.stdout.splitlines()))
        standard=one([seed,0,0,0,0,0,0])
        digest=sha256(prefix.read_bytes()).hexdigest()
        require([[digest,*row] for row in standard]==rows,"baseline replay mismatch")
        tape=events.read_bytes()
        totals=family(tape,seed,record)
        experiments=[]
        for case in inputs(totals):
            result=one(case)
            require(len(result)==1,"one result expected")
            experiments.append(validate(case,result[0]))
        return tape,experiments


def launch(panel,out,jobs=1,binaries=None):
    if jobs<=0:
        raise ValueError("use positive worker count")
    data,cases=eligible(panel)
    began=time.monotonic()
    out.mkdir(parents=True)
    (out/"ledger").mkdir()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(jobs) as pool:
        for alt in (False,True):
            exe=binaries/("alt" if alt else "main") if binaries else build(Path(tmp),alt)
            def task(s):
                return simulate(exe,s,data[s],cases[s,"independent",2400])
            name="alternate" if alt else "panel"
            seeds=list(data)[:4 if alt else len(data)]
            with (out/(name+".csv")).open("x",newline="") as f:
                dst=csv.DictWriter(f,fieldnames=COLUMNS,lineterminator="\n")
                dst.writeheader()
                for i,(seed,(tape,rows)) in enumerate(zip(seeds,pool.map(task,seeds),strict=True),1):
                    path=out/"ledger"/f"{seed}.z"
                    if alt:
                        require(tape==zlib.decompress(path.read_bytes()),"alternate base changed")
                    else:
                        path.write_bytes(zlib.compress(tape))
                    dst.writerows(rows)
                    f.flush()
                    print(f"{name} {i}/{len(seeds)} in {time.monotonic()-began:.1f}s",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("opening_panel",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=1)
    args=cli.parse_args()
    launch(args.opening_panel,args.out,args.jobs)
