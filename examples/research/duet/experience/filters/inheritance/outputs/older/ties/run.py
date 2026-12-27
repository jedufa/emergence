"""Apply D to E on equal or unequal recent balances with C to B maintained."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[8]))
from examples.research.duet.experience.filters.inheritance.outputs.older import run as old


FRESH=[3770000021+8303*i for i in range(12)]
FIELDS=[*old.FIELDS,*FRESH]
MODES=("baseline","always","ties_only","different_only")
KEYS=("possible","sampled","scores","actions","gather","rest")
EXTRA=[f"{label}_{k}" for label in ("tie","non_tie") for k in KEYS]
HEADER=old.HEADER[:3]+EXTRA+old.HEADER[3:]


def customize(cu,level,directory,alternate):
    old.customize(cu,level,directory,alternate)
    main=directory/"long.cpp"
    body=main.read_text()
    replace=old.base.ref.opening.replace
    body=replace(main,body,"struct LongWatch : Watch {",
                 '#include "../filters/inheritance/outputs/older/ties/condition.hpp"\nstruct LongWatch : Watch {')
    body=replace(main,body,"Older audit;","Conditional audit;")
    body=replace(main,body,"w.audit=Older{};","w.audit=Conditional{};")
    main.write_text(replace(main,body,"mode<5","mode<4"))


def groups(alt):
    return [[FIELDS[0],FRESH[0]]] if alt else [FIELDS[i:i+4] for i in range(0,len(FIELDS),4)]


def launch(root,jobs,alt=False):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=old.base.ref.opening.build(Path(work),"alt" if alt else "main",old.base.ref.opening.HERE/"long.cpp",
                                       customize=customize)
        print("Compiled.",flush=True)
        def one(fields):
            folder=root/str(fields[0])
            folder.mkdir()
            line=" ".join(map(str,[old.SEED,*fields]))+"\n"
            with (folder/"windows").open("xb") as out,(folder/"receipts").open("xb") as log:
                subprocess.run([exe,folder/"prefix"],text=True,input=line,stdout=out,stderr=log,check=True)
            print("finished",fields,flush=True)
        list(pool.map(one,groups(alt)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("--jobs",type=int,default=4,choices=range(1,5))
    cli.add_argument("--alt",action="store_true")
    args=cli.parse_args()
    launch(args.raw,args.jobs,args.alt)
