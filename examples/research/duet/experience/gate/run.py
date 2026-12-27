"""Generate and validate the population ceiling, partner and timing panels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.gate.build import build
from examples.research.duet.experience.upkeep import analyze as a

SEEDS = [4210000037 + 14723*i for i in range(40)]
TIMING = [4220000009 + 10391*i for i in range(64)]
CELLS = [(h,h,c,n) for h,c,n in product((40,60),(384,512),(4,8))]
TIMED = [(h,t,512,4) for h,t in product((40,60),repeat=2)]
SPEC = a.schedule("free")
SAME = ("40_4","40_8","60_4","60_8")
OBS = "edges mutual winners births same_pair same_site same_leader".split()
FLOW = ("""early late limit neighborhood families living_new live rest ready edges directed mutual
sites winners free_before free_after full delivered reserves below older died under30 young old
dead_parent dead_new_parent starvation lifespan successors both new_parent sample waste inhibited
resource""").split() + [f"alt_{i}_{name}" for i in SAME for name in OBS]
HEADER = [*FLOW,*a.HEADER]
KNOWN = {40:"9f65c2369a1bf34d9a61f15a8e8ae6cb1a1cbb1c311af7e696279c5de67a8c4c",
         60:"8e75e0ef6c19f77ccf6c709f661f5b37d18c7f2957291635349ad89882d59071"}


def cases(timing):
    return [(s,*c) for s in (TIMING if timing else SEEDS) for c in (TIMED if timing else CELLS)]


def base(case,rows):
    s,h,t,cap,n = case
    a.require(len(rows)==len(SPEC) and all(len(r)==len(HEADER) for r in rows),"columns or length")
    native = []
    for row,(phase,part) in zip(rows,SPEC,strict=True):
        a.require(row[:4]==list(map(str,(h,t,cap,n))),"case identity")
        r=row[len(FLOW):]
        threshold=(h if part<=12 else t) if phase=="source" else 60
        a.require(r[1]==str(threshold),"mating schedule")
        native.append([r[0],"free",*r[2:]])
    return native


def validate(case,rows):
    s,h,t,cap,n = case
    table = a.validate(s,"free",base(case,rows))
    for raw,(phase,part) in zip(rows,SPEC,strict=True):
        v=table[phase,part]
        x=dict(zip(FLOW,map(int,raw[:len(FLOW)]),strict=True))
        before=table.get((phase,part-1),table.get(("source",24)) if phase!="source" else None)
        prev=before["active"] if before else 256
        families=before["families"] if before else 0
        new=before["living_new"] if before else 0
        seats=cap if phase=="source" else 512
        k=v["ticks"]
        born=v["births"]
        a.require(min(x.values())>=0 and prev+born==v["active"]+x["died"] and
                  v["active"]<=seats and born==x["delivered"] and
                  x["live"]+x["died"]==v["decisions"] and x["live"]+x["free_before"]==k*seats
                  and x["free_before"]==born+x["free_after"] and x["full"]<=k,
                  "population or vacancy ledger")
        a.require(x["live"]>=x["rest"]>=x["ready"]>=x["directed"]>=2*x["mutual"]
                  and x["directed"]<=2*x["edges"]<=(n if phase=="source" else 4)*x["ready"]
                  and x["mutual"]>=x["sites"]>=x["winners"]>=born,
                  "pairing and allocation")
        threshold=int(raw[len(FLOW)+1])
        a.require(2*born*threshold<=x["reserves"] and x["older"]>=born*threshold
                  and x["reserves"]-x["older"]>=born*threshold
                  and x["below"]<=2*born*(threshold==40),"parent reserves")
        a.require(x["under30"]<=x["young"]<=x["died"]-x["old"]
                  and x["lifespan"]<=x["old"] and x["starvation"]<=x["died"]
                  and x["dead_new_parent"]<=x["dead_parent"]<=x["died"]
                  and x["both"]<=x["successors"]<=born
                  and x["living_new"]==new+x["new_parent"]-x["dead_new_parent"]
                  and x["living_new"]<=x["families"]<=v["active"]
                  and x["new_parent"]<=x["families"]-families+x["dead_parent"]<=2*born,
                  "parenthood or death")
        a.require(v["start"]+k<512 or x["families"]==x["living_new"],"lingering founder")
        start=v["start"]
        m=(start+k-1+s)//1021-(start-1+s)//1021
        a.require(m==x["sample"] and x["inhibited"]<=m*1024 and x["waste"]<=4095*m*1024,
                  "sampling times")
        for code in SAME:
            e,r,u,b,y,z,l=(x["alt_"+code+"_"+k] for k in OBS)
            a.require(e>=r>=u>=b>=l>=y>=z and (not e or (phase=="source" and m>0)),
                      "shadow chain")
            if code==f"{threshold}_{n}" and phase=="source":
                a.require(b==z,"shadow disagreement")
        for a1,a2 in (("40_4","40_8"),("60_4","60_8"),("60_4","40_4"),("60_8","40_8")):
            a.require(x["alt_"+a1+"_edges"]<=x["alt_"+a2+"_edges"],"nonmonotone edge count")
        v.update(x)
    return table


def read(panel,timing=False):
    data={}
    with panel.open(newline="") as src:
        reader=csv.reader(src)
        a.require(next(reader,None)==HEADER,"column identities")
        for case in cases(timing):
            rows=[next(reader,[]) for _ in SPEC]
            data[case]=validate(case,rows)
        a.require(next(reader,None) is None,"trailing cases")
    if timing:
        for seed in TIMING:
            for h in (40,60):
                x,y = [data[seed,h,t,512,4] for t in (40,60)]
                for i in range(1,13):
                    p,q=x["source",i],y["source",i]
                    a.require(all(p[k]==q[k] for k in p if k!="late"),"unshared first half")
    return data


def request(case,tape=False):
    return (" ".join(map(str,(*case,int(tape))))+"\n").encode()


def simulate(exe,case):
    p=subprocess.run([exe],input=request(case),capture_output=True)
    if p.returncode:
        raise RuntimeError(f"{case}: {p.stderr[-500:]}")
    validate(case,list(csv.reader(p.stdout.decode().splitlines())))
    return p.stdout


def run_cases(path,jobs,timing=False,offset=0,stop=None):
    todo=cases(timing)
    if not (0<=offset<(stop if stop is not None else len(todo))<=len(todo)) or jobs<1:
        raise ValueError("case range or concurrency")
    todo=todo[offset:stop]
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe=build(Path(work))
        with path.open("xb") as out:
            out.write((",".join(HEADER)+"\n").encode())
            for i,raw in enumerate(pool.map(lambda k:simulate(exe,k),todo),1):
                out.write(raw)
                out.flush()
                if not i%4 or i==len(todo):
                    print(f"{i}/{len(todo)} in {time.monotonic()-start:.1f}s",flush=True)


def control(exe,threshold,original):
    case=(3960000067,threshold,threshold,512,4)
    with tempfile.TemporaryFile() as output:
        p=subprocess.run([exe],input=request(case,True),stdout=output,stderr=subprocess.PIPE,check=True)
        output.seek(0)
        rows=list(csv.reader(output.read().decode().splitlines()))
    native=base(case,rows)
    if not original:
        validate(case,rows)
    raw="".join(",".join([r[0],str(threshold),*r[2:]])+"\n" for r in native).encode()
    a.require(sha256(raw).hexdigest()==KNOWN[threshold],"original windows")
    a.require(len(p.stderr)>0,"no state or lifecycle tape")
    return dict(minimum=threshold,reference=int(original),measurements=KNOWN[threshold],
                tape_bytes=len(p.stderr),tape=sha256(p.stderr).hexdigest())


def controls(out,examples=None):
    values=[]
    with tempfile.TemporaryDirectory() as work:
        for original in (False,True):
            d=Path(work)/str(int(original))
            d.mkdir()
            exe=(examples/("b" if original else "a")/"world" if examples else build(d,original=original))
            for h in (40,60):
                row=control(exe,h,original)
                values.append(row)
                print(row,flush=True)
    for x,y in zip(values[:2],values[2:],strict=True):
        a.require(dict(x,reference=1)==y,"modified inactive setting")
    a.write(out,values)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=5)
    cli.add_argument("--offset",type=int,default=0)
    cli.add_argument("--stop",type=int)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument("--controls",action="store_true")
    mode.add_argument("--timing",action="store_true")
    args=cli.parse_args()
    if args.controls:
        controls(args.out)
    else:
        run_cases(args.out,args.jobs,args.timing,args.offset,args.stop)
