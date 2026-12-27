"""Read the actual personal history buffers at the archived challenge boundary."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.linkage import run, verify
from examples.research.duet.experience.opening.gradual.audit import table
from examples.research.duet.experience.origin_link import trace
from examples.research.duet.experience.upkeep.run import require

DATA=HERE/"data"
CASES=HERE.parent/"dissect"/"data"
COLUMN="pool seed uid count balances".split()


def read_source(seed,path,digest):
    blob=zlib.decompress(path.read_bytes())
    require(verify.encode(blob)==digest,"wrong historical frame")
    agents=trace.snapshot(blob)
    return {uid:tuple(a[3]) for uid,a in agents.items()}


def build(frames,keys,selected):
    result=[]
    records=[]
    all_count=Counter()
    first={}
    for seed,digest in keys.items():
        history=read_source(seed,frames/f"{seed}.source.z",digest)
        local=Counter(history.values())
        for uid,values in sorted(history.items()):
            first.setdefault(values,(seed,uid))
        all_count.update(local)
        if seed in selected:
            own={}
            for uid,values in sorted(history.items()):
                own.setdefault(values,uid)
            for values,count in sorted(local.items()):
                result.append(dict(pool=seed,seed=seed,uid=own[values],count=count,
                                   balances=" ".join(map(str,values))))
        records.append(dict(seed=seed,sha256=digest,active=len(history),unique=len(local),
                            **{f"length_{i}":sum(len(x)==i for x in history.values()) for i in range(7)}))
    for values,count in sorted(all_count.items()):
        seed,uid=first[values]
        result.append(dict(pool=0,seed=seed,uid=uid,count=count,balances=" ".join(map(str,values))))
    return {"frames.csv":table(records),**dict(verify.split("balances",result))}


def selected(cases):
    return {json.loads(f.read_text())["seed"] for f in cases.glob("*.json")}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("frames",type=Path)
    cli.add_argument("--cases",type=Path,default=CASES)
    cli.add_argument("--write",type=Path)
    args=cli.parse_args()
    outputs=build(args.frames,run.sources(),selected(args.cases))
    if args.write:
        args.write.mkdir(parents=True)
        for k,b in outputs.items():
            (args.write/k).write_bytes(b)
    else:
        require({f.name for f in DATA.iterdir()}==set(outputs),"input membership")
        for k,b in outputs.items():
            require((DATA/k).read_bytes()==b,"different observations "+k)
    print("Matched personal histories from the 243 source frames.")


if __name__=="__main__":
    main()
