"""Return the fourth reading under the frozen inheritance challenge."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.filters.inheritance.outputs import run as base, verify as v
from examples.research.duet.experience.upkeep.run import require

FOCUS=3865815913
GROUPS=("restore","keep","keep_delayed","restore_delayed")
HEADER=["branch",*["delayed" if k=="prior" else k for k in base.HEADER]]


def select():
    origins=v.read(base.DATA/"origins.csv")
    require([int(r["seed"]) for r in origins]==base.ref.SEEDS,"founders")
    chosen=[int(r["seed"]) for r in origins if int(r["fourth"])]
    require(len(chosen)==14 and FOCUS in chosen,"selection")
    return chosen


def customize(cu,level,directory,alternate):
    base.customize(cu,level,directory,alternate)
    main=directory/"long.cpp"
    before,driver=main.read_text().rsplit("int main(int argc,char** argv) {",1)
    first,rest=driver.split("    unsigned key;",1)
    require("return count==5" in rest,"driver version")
    body=before+"int main(int argc,char** argv) {"+first+(HERE/"continue.cpp").read_text()
    replace=base.ref.opening.replace
    # Inspect probes are off for all four continuations, including full restoration.
    main.write_text(replace(main,body,"} else test.inspect=true;",
                            '} else test.inspect=phase!="restore";'))
    path=directory.parent/"filters/inheritance/outputs/split.hpp"
    text=path.read_text()
    for before,after in [("oriented==Taps{0,-1,1}","oriented==Taps{0,-1,0,1}"),
                         ("oriented==Taps{1,-2,1}","false"),("oriented==Taps{-1,0,1}","false")]:
        text=replace(path,text,before,after)
    path.write_text(text)


def run(root,jobs,alt):
    seeds=[FOCUS] if alt else select()
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=base.ref.opening.build(Path(work),"alt" if alt else "main",base.ref.opening.HERE/"long.cpp",
                                   customize=customize)
        def one(seed):
            folder=root/str(seed)
            folder.mkdir()
            with (folder/"windows").open("xb") as out,(folder/"receipts").open("xb") as log:
                subprocess.run([exe,folder/"prefix"],text=True,input=f"{seed}\n",
                               stdout=out,stderr=log,check=True)
            print("finished",seed,flush=True)
        list(pool.map(one,seeds))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--alt",action="store_true")
    args=cli.parse_args()
    run(args.raw,args.jobs,args.alt)
