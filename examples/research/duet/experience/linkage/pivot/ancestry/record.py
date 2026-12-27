"""Re-run a selected world from founders and keep the two exact packet lineages."""
import argparse
from array import array
from functools import reduce
from hashlib import sha256
import json
from operator import xor
from pathlib import Path
from struct import Struct
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.linkage.pivot import study
from examples.research.duet.experience.opening import run as opening
from examples.research.duet.experience.origin_link import trace
from examples.research.duet.experience.upkeep.run import require

WIRE=Struct("<5I4B")
FIELDS="child step parent_a parent_b proposals_before a0 a1 b0 b1 side".split()


def draw_key(seed,step):
    r,m=trace.rotate,trace.MASK
    tick=step-1
    x=seed^r(1,13)^r(tick,3)^0x9e3779b9^3
    y=r(seed,11)^r(1,19)^r(tick,9)^0xbb67ae85
    x=(x+r(y,15))&m
    y^=r(x,21)
    return (x+r(y,9))&m,y


def transmission(seed,row,limit,record):
    uid,step,a,b,before,a0,a1,b0,b1,side=record
    widths=((a0,a1),(b0,b1))
    require(0<a<b<uid and 0<step<=72000 and side in (0,1)
            and all(0<=v<=6 for v in (a0,a1,b0,b1)) and 0<=before
            and (step>57600 or not before),"invalid transmission record")
    key=draw_key(seed,step)
    bits=reduce(xor,trace.draws(key,0x71cf02,uid))
    donor=(bits>>side)&1
    selected=donor
    proposal=0
    if step>57600:
        index=before
        for s in (0,1):
            for r in range(1,min(widths[s])):
                if reduce(xor,trace.draws(key,0x71d56f,uid,s,r))%8>=4:
                    continue
                index+=1
                if s==side and r==row:
                    proposal=index
                    if index<=limit:
                        selected=1-donor
    return dict(parent=(a,b)[side],ordinary=donor,donor=selected,proposal=proposal,
                selected_width=widths[side][selected],ordinary_width=widths[side][donor])


def index_tape(blob):
    size=len(blob)//WIRE.size
    slots=array("I",[0])*(257+size)
    for position,event in enumerate(WIRE.iter_unpack(blob)):
        uid=event[0]
        require(256<uid<len(slots) and not slots[uid],"birth tape identity")
        slots[uid]=position+1
    return slots


def lineage(case,body,slots,snapshot,high):
    event=case["event"]
    limit=case["high"]-int(not high)
    uid,side=event["child"],event["side"]
    path=[]
    entry=None
    while uid>256:
        raw=[*WIRE.unpack_from(body,(slots[uid]-1)*WIRE.size),side]
        require(raw[0]==uid,"tape offset")
        if raw[1]<=57600 and entry is None:
            width,values=snapshot[uid][0][side]
            entry=dict(uid=uid,side=side,width=width,bases=list(values))
        via=transmission(case["seed"],event["row"],limit,raw)
        path.append(raw)
        uid,side=via["parent"],via["donor"]
    require(entry is not None,"no pre-challenge ancestor")
    return dict(founder=uid,side=side,entry=entry,path=path[::-1])


def replay(exe,case,source):
    seed=case["seed"]
    event=case["event"]
    args=[seed,case["field"],event["step"],case["high"]]
    with tempfile.TemporaryDirectory() as work:
        frames,tape,prefix=[Path(work)/name for name in ("frames","births","prefix")]
        q=subprocess.run([exe,frames,tape,prefix],input=" ".join(map(str,args))+"\n",
                         text=True,capture_output=True)
        require(not q.returncode,f"failed {seed} {q.returncode} {q.stderr[-400:]}")
        parts=[]
        with frames.open("rb") as src:
            for line in q.stderr.splitlines():
                end,again=map(int,line.split())
                require(end==again and end-src.tell()>=trace.NATIVE_BYTES,"incorrect boundary")
                parts.append(src.read(end-src.tell()))
            require(len(parts)==3 and not src.read(1),"frame count")
        entry,low,high=parts
        require(sha256(entry).hexdigest()==source[seed],"founder replay mismatch")
        require(study.inspect(seed,{k:event[k] for k in study.FOCUS},low,high)==event,
                "different post-birth material")
        snapshot=trace.snapshot(entry)
        body=tape.read_bytes()
        index=index_tape(body)
        return dict(seed=seed,field=case["field"],source=source[seed],low_hash=event["low"],
                    high_hash=event["high"],births=len(index)-257,tape=sha256(body).hexdigest(),
                    columns=FIELDS,low=lineage(case,body,index,snapshot,False),
                    high=lineage(case,body,index,snapshot,True))


def save(folder,result):
    path=folder/f'{result["seed"]}_{result["field"]}.json'
    def render(side):
        data=result[side].copy()
        path=data.pop("path")
        lines=",\n".join(json.dumps(row,separators=(",",":")) for row in path)
        return json.dumps(data,separators=(",",":"))[:-1]+',"path":[\n'+lines+']}'
    meta={k:v for k,v in result.items() if k not in ("low","high")}
    head=json.dumps(meta,separators=(",",":"))[:-1]
    text=head+',\n"low":'+render("low")+',\n"high":'+render("high")+'}\n'
    require(json.loads(text)==result,"path serialization")
    with path.open("x") as out:
        out.write(text)
    print("saved",path.name,len(text),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--cases",type=Path,default=HERE.parent/"data")
    cli.add_argument("--index",type=int)
    cli.add_argument("--exe",type=Path)
    args=cli.parse_args()
    paths=sorted(args.cases.glob("*.json"))
    if args.index is not None:
        require(0<=args.index<len(paths),"case index")
        paths=[paths[args.index]]
    require(paths,"no pivot history")
    args.out.mkdir(parents=True)
    source=study.run.sources()
    with tempfile.TemporaryDirectory() as work:
        exe=args.exe.resolve() if args.exe else opening.build(Path(work),source=HERE/"history.cpp")
        for path in paths:
            save(args.out,replay(exe,json.loads(path.read_text()),source))


if __name__=="__main__":
    main()
