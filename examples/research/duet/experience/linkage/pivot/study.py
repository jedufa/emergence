"""Bracket opposite outcomes under a prefix of donor switches, then retest the two histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import reduce
from hashlib import sha256
import json
from operator import xor
from pathlib import Path
from struct import pack, unpack_from
import subprocess
import sys
import tempfile
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.linkage import measure, run, verify
from examples.research.duet.experience.origin_link import trace
from examples.research.duet.experience.upkeep.run import require

STATS="start ticks living births decisions paid".split()
FOCUS="child parent_a parent_b side row original step".split()
ACTION="step uid site energy low_action high_action".split()


def keys(seed,field):
    index=run.ref.SEEDS.index(seed)
    j=[seed,*run.fields(seed)].index(field)
    return [3949000011+11*(16*(5*index+j)+r) for r in range(16)]


def assignments(archive=None):
    known=run.origins.recent() | set(run.ref.SEEDS)
    if archive:
        known.update(run.origins.historical(archive))
    known.update(3950000034+16249*i for i in range(512))
    known.update(3907000049+7489*i for i in range(57))
    for k in run.ref.SEEDS:
        known.update(run.fields(k))
    values={f for k in run.ref.SEEDS for original in [k,*run.fields(k)] for f in keys(k,original)}
    require(len(values)==81920 and not values&known,"key assignment")


def selected(seed,windows,states,legacy):
    h=measure.check(seed,windows,states,legacy)
    digests={(int(s["field"]),s["arm"]):s["sha256"] for s in states}
    for f in [seed,*run.fields(seed)]:
        ends=[]
        for arm in ("whole","rows"):
            v=h[f,arm]
            ends.append(dict(start=57600,ticks=v["ticks"],living=v["alive"],births=v["births"],
                             decisions=v["decisions"],paid=v["paid"],applied=v["switched"],
                             digest=digests[f,arm]))
        if bool(ends[0]["living"])!=bool(ends[1]["living"]):
            require(ends[1]["applied"]>0,"disagreement without a switch")
            yield seed,f,ends


def roster(groups):
    legacy=measure.prior()
    return [task for seed,(windows,states) in groups for task in selected(seed,windows,states,legacy)]


def episode(exe,path,seed,field,k,target=0,step=0):
    future=[field,*keys(seed,field)] if target else []
    line=" ".join(map(str,[seed,field,k,target,step,*future]))+"\n"
    with tempfile.TemporaryDirectory() as work:
        out=Path(work)/"frames"
        p=subprocess.run([exe,path,out],input=line,text=True,capture_output=True)
        require(not p.returncode,f"failed {seed} {field} {k} {p.returncode} {p.stderr[-400:]}")
        rows=iter(csv.reader(p.stdout.splitlines()))
        if step:
            return [dict(zip(ACTION,map(int,r),strict=True)) for r in rows]
        offsets=[tuple(map(int,s.split())) for s in p.stderr.splitlines()]
        require(len(offsets)==(19 if target else 1) and all(a==b for a,b in offsets),"offsets")
        it=iter(offsets)
        with out.open("rb") as src:
            def frame():
                end,_=next(it)
                blob=src.read(end-src.tell())
                require(src.tell()==end and len(blob)>=trace.NATIVE_BYTES,"frame size")
                return blob
            def decode(cols):
                return dict(zip(cols,map(int,next(rows)),strict=True))
            def terminal(cols):
                record=decode(cols)
                data=frame()
                require(unpack_from("<Q",data,8)[0]==record["start"]+record["ticks"]
                        and unpack_from("<Q",data,24)[0]==record["living"],"native clock/count")
                return dict(**record,digest=sha256(data).hexdigest())
            trial=terminal([*STATS,"proposals","applied"])
            if not target:
                require(next(rows,None) is None and not src.read(1),"unexpected cutoff data")
                return trial
            event=decode(FOCUS)
            entry=frame()
            results=[dict(field=f,**terminal(STATS)) for f in future]
            require(next(rows,None) is None and not src.read(1),"trailing observations")
            require(results[0]["digest"]==trial["digest"],"restart failed")
            return trial,event,entry,results


def narrow(ends,simulate):
    lo,hi=ends[0]["applied"],ends[1]["applied"]
    require(lo==0 and hi>0 and bool(ends[0]["living"])!=bool(ends[1]["living"]),"invalid bracket")
    path=[]
    for k,end in zip((lo,hi),ends):
        trial=simulate(k)
        require(all(trial[name]==v for name,v in end.items()),"endpoint disagreement")
        path.append(trial)
    require(path[1]["proposals"]==hi,"truncated full treatment")
    while hi-lo>1:
        k=(hi+lo)//2
        trial=simulate(k)
        require(trial["applied"]==k and trial["proposals"]>=k,"cutoff count")
        path.append(trial)
        if bool(trial["living"])==bool(ends[0]["living"]):
            lo=k
        else:
            hi=k
    return path,hi


def donor(seed,event):
    """Independent Python reconstruction of the two relevant counter addresses."""
    t=event["step"]-1
    rotate,mask=trace.rotate,trace.MASK
    x=seed^rotate(1,13)^rotate(t,3)^0x9e3779b9^3
    y=rotate(seed,11)^rotate(1,19)^rotate(t,9)^0xbb67ae85
    x=(x+rotate(y,15))&mask
    y^=rotate(x,21)
    key=((x+rotate(y,9))&mask,y)
    side=event["side"]
    choice=reduce(xor,trace.draws(key,0x71cf02,event["child"]))
    switch=reduce(xor,trace.draws(key,0x71d56f,event["child"],side,event["row"]))
    require((choice>>side)&1==event["original"] and switch%8<4,"donor or swap")
    return choice,switch


def inspect(seed,event,low,high):
    row,side=event["row"],event["side"]
    parent=event["parent_b" if side else "parent_a"]
    orig=event["original"]
    start,stop=len(trace.layout(row)),len(trace.layout(row+1))
    require(unpack_from("<Q",low,8)[0]==event["step"],"birth time")
    a,b=trace.snapshot(low),trace.snapshot(high)
    child=event["child"]
    require(list(a)==list(b) and [i for i in a if a[i]!=b[i]]==[child],"other agent changed")
    require(a[child][2]==0 and not any(a[child][1]),"newborn memory")
    def packet(s):
        require(row<s[0],"missing packet")
        return list(s[1][start:stop])
    x,y=packet(a[child][0][side]),packet(b[child][0][side])
    require(x==packet(a[parent][0][orig]) and y==packet(a[parent][0][1-orig]) and x!=y,
            "wrong physical packet")
    # Locate the packet by serialized slot order, then compare every byte
    # outside it, including native fields, silent counters and histories.
    offset=trace.NATIVE_BYTES
    for uid,(copies,state,age,readings) in a.items():
        if uid==child:
            offset+=4+start+(4+len(copies[0][1]) if side else 0)
            break
        offset+=8+sum(len(c[1]) for c in copies)+16+4*(len(state)+1+len(readings))+8*min(2,age)
    patch=pack(f"<{len(y)}b",*y)
    require(low[:offset]+patch+low[offset+len(y):]==high,"difference outside focal packet")
    choice,swap=donor(seed,event)
    return dict(**event,choice_draw=choice,swap_draw=swap,byte_offset=offset,
                native=sha256(low[:trace.NATIVE_BYTES]).hexdigest(),low=sha256(low).hexdigest(),
                high=sha256(high).hexdigest(),packet_before=x,packet_after=y,
                partner=packet(a[child][0][1-side]) if a[child][0][1-side][0]>row else None)


def run_case(exe,snapshots,source,task):
    seed,field,ends=task
    body=zlib.decompress((snapshots/f"{seed}.source.z").read_bytes())
    require(sha256(body).hexdigest()==source[seed],"source identity")
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/"source"
        path.write_bytes(body)
        def trial(k,target=0,step=0):
            return episode(exe,path,seed,field,k,target,step)
        path_rows,high=narrow(ends,trial)
        print("isolated",seed,field,high,"after",len(path_rows),"cutoffs",flush=True)
        a,b=[trial(k,high) for k in (high-1,high)]
        require(a[0] in path_rows and b[0] in path_rows and a[1]==b[1],"bracket changed")
        match=inspect(seed,a[1],a[2],b[2])
        actions=trial(high,0,match["step"])
        require(actions and match["step"]<actions[0]["step"]<=72000,"first action missing")
        return dict(seed=seed,field=field,cutoffs=path_rows,high=high,event=match,
                    choices=actions,low_fields=a[3],high_fields=b[3])


def compile_exe(path):
    subprocess.run(["g++","-std=c++20","-DDUET_UNITS=2","-fno-strict-aliasing","-O3",
                    HERE/"find.cpp","-o",path],check=True)


def save(folder,result):
    path=folder/f'{result["seed"]}_{result["field"]}.json'
    with path.open("x") as dst:
        dst.write(json.dumps(result,indent=2)+"\n")
    print("finished",path.name,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshots",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--index",type=int,help="single disagreement, zero-based order")
    args=cli.parse_args()
    require(args.jobs>0,"workers")
    assignments(args.archive)
    source=run.sources(args.archive)
    tasks=roster(verify.saved_records(verify.DATA,source))
    if args.index is not None:
        require(0<=args.index<len(tasks),"case number")
        tasks=[tasks[args.index]]
    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool:
        exe=Path(tmp)/"find"
        compile_exe(exe)
        def worker(task):
            save(args.out,run_case(exe,args.snapshots,source,task))
        list(pool.map(worker,tasks))


if __name__=="__main__":
    main()
