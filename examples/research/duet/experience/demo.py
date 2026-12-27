"""Replay a ranked memory origin locally on a CPU. Only Python and g++ are required."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parent/"memory"
STAGES=(6,12,24)
FOCUS={0:"early success",1:"persistent strict failure",3:"early extinction",7:"late success"}
HEADER=("seed host units stage connected carry opposing motor alive births breeders mutations ticks "
        "decisions risk gathers risky good bad earned lost first checked pairs visible up down both "
        "neither steady changed altered matched prefer avoid stable absent coded inexact").split()


def keys(i):
    if i not in range(96):
        raise ValueError("use an origin from 0 to 95")
    return 1280000013+2113*i,1290000019+2143*i


def fingerprints(path=ROOT/"fingerprints.txt"):
    rows=[line.split() for line in path.read_text().splitlines()]
    if len(rows)!=96 or any(r[:1]!=[str(i)] or len(r)!=2 or len(r[1])!=64 for i,r in enumerate(rows)):
        raise ValueError("expected one fingerprint for each origin in order")
    return [r[1] for r in rows]


def record(i,blocks):
    if hashlib.sha256(b"".join(blocks)).hexdigest()!=fingerprints()[i]:
        raise ValueError("replay differs from archived rows, check the exact source and toolchain")
    lists=[list(csv.reader(b.decode("ascii").splitlines())) for b in blocks]
    if list(map(len,lists))!=[31,49] or lists[0][:7]!=lists[1][:7]:
        raise ValueError("inconsistent source history")
    output=[]
    for block in lists:
        by_stage={r[3]:dict(zip(HEADER,r,strict=True)) for r in block}
        for phase in ((6,) if block is lists[0] else (12,24)):
            donor=by_stage[str(phase)]
            prefix="" if phase==6 else f"{phase}_"
            intact=by_stage[prefix+"ongoing"]
            repeated=by_stage[prefix+"control"]
            output.append([phase*2400,*(int(donor[k]) for k in ("opposing","alive")),
                           int(intact["alive"]),int(repeated["alive"]),int(intact["breeders"])])
    return output


def simulate(i):
    seed,host=keys(i)
    print(f"Origin {i}    Source {seed}    Host {host}",flush=True)
    if i in FOCUS:
        print(f"Selected illustration of {FOCUS[i]}.",flush=True)
    blocks=[]
    with tempfile.TemporaryDirectory() as work:
        for name,ticks in (("acquire",14400),("continue",57600)):
            path=Path(work)/name
            print(f"Compiling and replaying through {ticks:,} source ticks...",flush=True)
            subprocess.run(["g++","-std=c++20","-O3","-fno-strict-aliasing","-DDUET_UNITS=2",
                            ROOT/(name+".cpp"),"-o",path],check=True)
            blocks.append(subprocess.check_output([path],input=f"{seed} {host}\n".encode()))
    rows=record(i,blocks)
    print("\nAll 80 emitted records match the archived fingerprint.")
    print("Both hosts require 60 for mating. New mutations continue.")
    print("\nTraining    Carriers / source    Intact    Repeat    Late breeders, intact")
    for t,carriers,total,on,off,children in rows:
        print(f"{t:>8,}      {carriers:>6} / {total:<6} {on:>8}  {off:>8}   {children:>12,}")
    print("\nIntact and Repeat count survivors at host tick 7,200.")
    print("Repeat substitutes the current level for the previous one at scoring.")
    print("Each trial reuses the same host seed and a fresh host state.")
    print("A single origin illustrates a trajectory. See DURATION.md for all 96.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--origin",type=int,default=7,help="0 to 95, default 7 illustrates late success")
    simulate(cli.parse_args().origin)
