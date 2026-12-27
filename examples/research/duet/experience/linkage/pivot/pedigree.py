"""Read the actual parents of the first differing agents from the matched native frames."""
import argparse
from functools import reduce
from hashlib import sha256
import json
from operator import xor
from pathlib import Path
from struct import unpack_from
import subprocess
import sys
import tempfile
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.linkage.pivot import study
from examples.research.duet.experience.linkage.pivot.ancestry.record import draw_key
from examples.research.duet.experience.linkage.pivot.dissect import capture
from examples.research.duet.experience.opening.gradual.audit import table
from examples.research.duet.experience.origin_link import trace
from examples.research.duet.experience.upkeep.run import require


def inspect(case,record,blob,offsets,output):
    require(capture.process(case,blob,offsets,output)==record,"different first choices")
    a,b,c,d=[int(line.split()[0]) for line in offsets.splitlines()]
    e=case["event"]
    origin=e["child"]
    birth=[trace.snapshot(frame)[origin][0] for frame in (blob[:a],blob[a:b])]
    for v in record["observations"]:
        # Native agent and parent ID arrays in full_evolution_v2.cu.
        uid,x,y=[unpack_from("<Q",blob,b+offset+8*v["slot"])[0] for offset in (32000,36096,40192)]
        require(uid==v["uid"] and 0<x<y<uid,"invalid frame identity")
        born=v["step"]-v["age"]-1
        relation="other"
        recipient=donor=""
        if uid==origin:
            require((x,y,born)==(e["parent_a"],e["parent_b"],e["step"]),"focal parents")
            relation="focal"
        elif origin in (x,y):
            recipient=int(y==origin)
            bits=reduce(xor,trace.draws(draw_key(case["seed"],born),0x71cf02,uid))
            donor=(bits>>recipient)&1
            require(donor==e["side"] and born>e["step"],"other focal strand")
            for arm,copies in zip(("low","high"),birth,strict=True):
                require(list(copies[donor][1])==v[arm]["strands"][recipient],
                        "different strand on transmission to the first actor")
            relation="offspring"
        yield dict(seed=case["seed"],field=case["field"],focal=origin,agent=uid,
                   parent_a=x,parent_b=y,born=born,choice=v["step"],relation=relation,
                   recipient=recipient,donor=donor,native=record["prior_native"])


def check(exe,folder):
    sources=study.run.sources()
    for path in sorted((HERE/"data").glob("*.json")):
        case=json.loads(path.read_text())
        record=json.loads((capture.HERE/"data"/path.name).read_text())
        seed=case["seed"]
        args=[seed,case["field"],case["high"],case["event"]["step"],case["choices"][0]["step"]]
        with tempfile.TemporaryDirectory() as work:
            entry,out=Path(work)/"entry",Path(work)/"out"
            source=zlib.decompress((folder/f"{seed}.source.z").read_bytes())
            require(sha256(source).hexdigest()==sources[seed],"wrong entrant")
            entry.write_bytes(source)
            q=subprocess.run([exe,entry,out],input=" ".join(map(str,args))+"\n",
                             text=True,capture_output=True,check=True)
            yield from inspect(case,record,out.read_bytes(),q.stderr,q.stdout)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshots",type=Path)
    cli.add_argument("--write",type=Path)
    cli.add_argument("--exe",type=Path)
    args=cli.parse_args()
    with tempfile.TemporaryDirectory() as work:
        exe=args.exe.resolve() if args.exe else Path(work)/"capture"
        if not args.exe:
            subprocess.run(["g++","-std=c++20","-DDUET_UNITS=2","-fno-strict-aliasing","-O3",
                            capture.HERE/"observation.cpp","-o",exe],check=True)
        data=table(list(check(exe,args.snapshots)))
    if args.write:
        with args.write.open("xb") as out:
            out.write(data)
    else:
        require((HERE/"parents.csv").read_bytes()==data,"different parent records")
    print("Matched the parents of the first differing agents.")


if __name__=="__main__":
    main()
