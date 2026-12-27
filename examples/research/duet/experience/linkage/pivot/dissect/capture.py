"""Reproduce the two cutoff histories and read out the first differing decision."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack_from
import subprocess
import sys
import tempfile
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.linkage.pivot import study
from examples.research.duet.experience.origin_link import trace
from examples.research.duet.experience.upkeep.run import require


def process(case,payload,offsets,output):
    seed=case["seed"]
    event,choices=case["event"],case["choices"]
    frames=[]
    start=0
    for line in offsets.splitlines():
        end,again=map(int,line.split())
        require(end==again and end-start>=trace.NATIVE_BYTES,"bad boundary")
        frames.append(payload[start:end])
        start=end
    require(len(frames)==4 and start==len(payload),"wrong frame count")
    birth_lo,birth_hi,lo,hi=frames
    fields={k:event[k] for k in study.FOCUS}
    birth=study.inspect(seed,fields,birth_lo,birth_hi)
    require(birth==event,"birth packet or hashes differ")
    require(lo[:trace.NATIVE_BYTES]==hi[:trace.NATIVE_BYTES] and
            unpack_from("<Q",lo,8)[0]+1==choices[0]["step"],"pre-choice state or clock")
    left,right=trace.snapshot(lo),trace.snapshot(hi)
    extracted=[]
    for row,action in zip(csv.reader(output.splitlines()),choices,strict=True):
        require(len(row)==16 and list(map(int,row[:6]))==[action[k] for k in study.ACTION],
                "different decision")
        slot,gain=map(int,row[6:8])
        uid=action["uid"]
        require(unpack_from("<Q",lo,32000+8*slot)[0]==uid and left[uid][2:]==right[uid][2:],
                "different subject or observation sequence")
        def circuit(data):
            copies,state,_,_=data[uid]
            return dict(strands=[list(values) for _,values in copies],hidden=list(state))
        extracted.append(dict(**action,slot=slot,gain=gain,native=list(map(int,row[8:15])),
                              age=left[uid][2],balances=list(left[uid][3]),
                              low=circuit(left),high=circuit(right),actions=row[-1]))
    return dict(seed=seed,field=case["field"],birth_low=birth["low"],birth_high=birth["high"],
                prior_low=sha256(lo).hexdigest(),prior_high=sha256(hi).hexdigest(),
                prior_native=sha256(lo[:trace.NATIVE_BYTES]).hexdigest(),observations=extracted)


def replay(exe,folder,case,source):
    seed=case["seed"]
    body=zlib.decompress((folder/f"{seed}.source.z").read_bytes())
    require(sha256(body).hexdigest()==source[seed],"entry digest")
    args=[seed,case["field"],case["high"],case["event"]["step"],case["choices"][0]["step"]]
    with tempfile.TemporaryDirectory() as work:
        entry,out=Path(work)/"entry",Path(work)/"out"
        entry.write_bytes(body)
        p=subprocess.run([exe,entry,out],input=" ".join(map(str,args))+"\n",
                         text=True,capture_output=True)
        require(not p.returncode,f"failed {seed} {p.returncode} {p.stderr[-400:]}")
        return process(case,out.read_bytes(),p.stderr,p.stdout)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshots",type=Path)
    cli.add_argument("destination",type=Path)
    cli.add_argument("--cases",type=Path,default=HERE.parent/"data")
    cli.add_argument("--index",type=int)
    cli.add_argument("--exe",type=Path)
    args=cli.parse_args()
    keys=study.run.sources()
    paths=sorted(args.cases.glob("*.json"))
    if args.index is not None:
        require(0<=args.index<len(paths),"case index")
        paths=[paths[args.index]]
    require(paths,"no pivot history")
    args.destination.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        exe=Path(work)/"capture"
        if args.exe:
            exe=args.exe.resolve()
        else:
            subprocess.run(["g++","-std=c++20","-DDUET_UNITS=2","-fno-strict-aliasing","-O3",
                            HERE/"observation.cpp","-o",exe],check=True)
        for path in paths:
            record=replay(exe,args.snapshots,json.loads(path.read_text()),keys)
            study.save(args.destination,record)


if __name__=="__main__":
    main()
