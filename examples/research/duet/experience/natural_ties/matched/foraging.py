"""Add read-only probes to the unmodified control of each matched study."""
import argparse
from pathlib import Path
import sys
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.natural_ties.matched import run

ORIGINAL=run.customize
GROUPS=("gain","loss","other_tie","unequal")
METRICS="probes different actions food rest to_food to_rest good bad zero actual opposite".split()
COLUMNS=["seed","field","part","sampled",*(g+"_"+k for g in GROUPS for k in METRICS)]


def customize(cu,level,directory,alternate):
    ORIGINAL(cu,level,directory,alternate)
    main=directory/"long.cpp"
    replace=run.base.ref.opening.replace
    site="    unsigned previous;"
    main.write_text(replace(main,main.read_text(),site,"""
    Forage::out.open(std::string(argv[1])+".sequence");
    if (!Forage::out) return 4;
"""+site))
    header=directory.parent/"natural_ties/matched/step.hpp"
    src=header.read_text()
    for before,after in (
        ("struct Effect {",'#include "foraging.hpp"\nstruct Effect {'),
        ("    Episode m{};","    Episode m{};\n    Forage observations;"),
        ("            if (group<0 ||", "            if (group<0) observations.observe(env,tick,z,j,row,key,d);\n"
         "            if (group<0 ||"),
        ("        m={};","""        if (!arm && field>=3907000049u) observations.emit(seed,field,part);
        m={};""")):
        src=replace(header,src,before,after)
    header.write_text(src)


def launch(raw,audit,jobs,lock=None):
    audit.mkdir()
    try:
        run.customize=customize
        run.launch(raw,jobs,False,lock)
    finally:
        run.customize=ORIGINAL
    with (audit/"foraging.csv").open("xb") as out:
        out.write((",".join(COLUMNS)+"\n").encode())
        for s in run.assign():
            source=raw/str(s)/"prefix.sequence.z"
            out.write(zlib.decompress(source.read_bytes()))
    for s in run.assign():
        (raw/str(s)/"prefix.sequence.z").rename(audit/f"{s}.sequence.z")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("audit",type=Path)
    cli.add_argument("--jobs",type=int,default=2,choices=range(1,20))
    cli.add_argument("--lock",type=Path)
    args=cli.parse_args()
    launch(args.raw,args.audit,args.jobs,args.lock)
