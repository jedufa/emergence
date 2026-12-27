"""Generate the private output interventions specified in PLAN.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.origin_link.no_new import run as ref
from examples.research.duet.experience.upkeep.run import require

DATA=ref.HERE/"data"
FIELDS=[3820000039+17383*i for i in range(4)]
GROUPS=("intact","all","named","other")
EXTRA="eligible_rows named_rows prior curve gap delta_named delta_other both cancel full".split()
HEADER=["prefix",*EXTRA,*ref.HEADER[1:]]


def select():
    with (DATA/"origins.csv").open(newline="") as src:
        observations=list(csv.DictReader(src))
    require([int(r["seed"]) for r in observations]==ref.SEEDS,"founders")
    chosen=[int(r["seed"]) for r in observations if int(r["frozen"])]
    require(len(chosen)==12 and not set(ref.SEEDS)&set(FIELDS),"sample")
    return chosen


def customize(cu,level,directory,alternate):
    ref.customize(cu,level,directory,alternate)
    main=directory/"long.cpp"
    src=main.read_text().split("int main(int argc,char** argv) {")
    require(len(src)==2,"driver")
    body=src[0]+(HERE/"drive.cpp").read_text()
    def change(before,after):
        nonlocal body
        body=ref.opening.replace(main,body,before,after)
    change("struct LongWatch : Watch {",('#define VERIFY_PATHS\n' if alternate else '')+
           '#include "../filters/inheritance/outputs/split.hpp"\nstruct LongWatch : Watch {')
    change("NoNew audit;","Partition audit; int subset{};")
    change("w.audit=NoNew{};","w.audit=Partition{}; w.audit.mode=w.subset;")
    change("    std::cout<<native", "    w.audit.emit();\n    std::cout<<native")
    main.write_text(body)
    field=directory.parent/"growth/field.hpp"
    site="                q.altered+=!std::equal(adj,adj+kActions,dest);"
    field.write_text(ref.opening.replace(field,field.read_text(),site,"""
                if constexpr (requires { observer.audit.partition(net,z.env.gain,val,adj,dest); })
                    observer.audit.partition(net,z.env.gain,val,adj,dest);
"""+site))


def launch(root,jobs,alt=False):
    seeds=select()
    if alt:
        seeds=seeds[::6]
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=ref.opening.build(Path(work),"alt" if alt else "main",ref.opening.HERE/"long.cpp",
                              customize=customize)
        def one(seed):
            folder=root/str(seed)
            folder.mkdir()
            line=" ".join(map(str,[seed,seed,*FIELDS]))+"\n"
            with (folder/"windows").open("xb") as out,(folder/"receipts").open("xb") as log:
                subprocess.run([exe,folder/"prefix"],text=True,input=line,stdout=out,stderr=log,check=True)
            print("finished",seed,flush=True)
        list(pool.map(one,seeds))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    cli.add_argument("--alt",action="store_true",help="only the prescribed technical controls")
    opts=cli.parse_args()
    launch(opts.raw,opts.jobs,opts.alt)
