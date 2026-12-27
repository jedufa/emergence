"""Attest to equality of monitored and alternate trajectories on two calibration origins."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.natural_ties.matched import verify as v

require=v.require
SEEDS=v.parent.CONTROL


def record(windows,types,states):
    """The same fields must be recoverable from either raw build or the compact tables."""
    calibration,digests=v.prior_calibration()
    controls=[]
    for seed in SEEDS:
        keys=[key for key in v.schedule() if key[0]==seed]
        blocks=[r for r in windows if int(r["seed"])==seed]
        moves=[r for r in types if int(r["seed"])==seed]
        require([tuple(r[k] for k in v.run.LABEL) for r in blocks]==
                [(*key,part) for key in keys for part in range(1,5)],"control ordering")
        terminal={}
        for i,key in enumerate(keys):
            _,field,arm=key
            if field==v.parent.f.ROSTER[seed][1]:
                branch=v.CALIBRATION[arm]
                for part,r in enumerate(blocks[4*i:4*i+4],1):
                    require({k:r[k] for k in v.COMMON}==calibration[seed,branch,part],
                            "calibration window")
                require(states[key]==digests[seed,branch],"calibration digest")
            terminal[f"{field}.{arm}"]=states[key]
        controls.append(dict(seed=seed,windows=len(blocks),transitions=len(moves),
                             windows_sha256=sha256(v.render(blocks)).hexdigest(),
                             transitions_sha256=sha256(v.render(moves)).hexdigest(),
                             terminal_sha256=terminal))
    return (json.dumps(controls,indent=2)+"\n").encode()


def raw_controls(primary,alternate):
    # This compares the original byte streams, including their interleaved order,
    # before canonicalizing for comparison with the compact study.
    v.parent.compare_alt(alternate,primary)
    windows=[]
    types=[]
    states={}
    references=v.parent.f.references()
    for seed in SEEDS:
        folder=primary/str(seed)
        history,blocks,moves=v.read(folder)
        v.parent.f.original(seed,history,references,folder)
        tags=["source","entry"]
        for r in blocks:
            if r["part"]==4:
                key=seed,r["field"],r["arm"]
                digest=""
                if r["active"]:
                    name=f'{r["field"]}.{r["arm"]}'
                    tags.append(name)
                    digest=sha256(v.parent.f.frame(folder,name)).hexdigest()
                states[key]=digest
        v.parent.receipts(folder,tags)
        windows.extend(blocks)
        types.extend(moves)
    return record(windows,types,states)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--alt",type=Path)
    cli.add_argument("--receipt",type=Path,default=HERE/"controls.json")
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    if bool(args.raw)!=bool(args.alt) or (args.write and not args.raw):
        cli.error("provide both --raw and --alt to make a new receipt")
    if args.raw:
        body=raw_controls(args.raw,args.alt)
        print("Byte agreement on raw windows and frames, including 6 monitored control histories.")
    else:
        body=record(*v.compact(v.DATA))
    if args.write:
        with args.receipt.open("xb") as out:
            out.write(body)
    require(args.receipt.read_bytes()==body,"alternate-build receipt drift")
    print("Verified 36 trajectory digests and 6 calibrations against the previous study.")
