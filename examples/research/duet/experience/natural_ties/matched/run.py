"""Match actual numbers of changed decisions in pairs of private S2400 histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.natural_ties import run as base, verify as parent

ARMS=("control","count_tie","count_unequal","type_tie","type_unequal","all_tie","all_unequal")
LABEL="seed field arm part".split()
EFFECT="applied original revised gains losses credit regret good_site bad_site positive negative".split()
WINDOW=LABEL+"""active power deep ticks decisions births paid checked_copies gathers good bad earned lost
                eligible candidates paired_ticks common applied_ticks""".split()+EFFECT
TYPES=LABEL+["real","other","candidates"]+EFFECT


def assign(archive=None):
    seen=base.origins.recent() | set(base.ref.SEEDS) | set(base.earlier.FIELDS)
    if archive:
        seen.update(base.origins.historical(archive))
    old=base.roster()
    seen.update(v for a in old.values() for v in a)
    keys=[3907000049+7489*i for i in range(57)]
    base.require(not seen.intersection(keys) and len(set(keys))==57,"overlap")
    if archive:
        print("Matched study fields distinct from",len(seen),"earlier keys.")
    return {seed:keys[3*i:3*i+3] for i,seed in enumerate(old)}


def customize(cu,level,directory,alternate):
    base.customize(cu,level,directory,alternate)
    main=directory/"long.cpp"
    body=main.read_text().split('    const bool study=phase=="test";')
    base.require(len(body)==2,"ordinary path")
    src=body[0]+(HERE/"branches.cpp").read_text()
    site="int main(int argc,char** argv) {"
    main.write_text(base.ref.opening.replace(main,src,site,'#include "../natural_ties/matched/step.hpp"\n'+site))
    # play normally also computes the full network-depth census after
    # every call. Here one call means a single tick. Step::emit collects
    # that census once every 3,600 steps, as in the multi-step driver.
    field=directory.parent/"growth/field.hpp"
    site="    q.census(z,env.kind==signal ? env.delay : env.delay+1);"
    field.write_text(base.ref.opening.replace(field,field.read_text(),site,"""
    if constexpr (requires { observer.plan; }) {
        q.births=z.m.births;
        q.changes=z.tally;
    } else q.census(z,env.kind==signal ? env.delay : env.delay+1);"""))


def launch(root,jobs,alt=False,lock=None):
    assignments=assign()
    if alt:
        assignments={key:assignments[key] for key in parent.CONTROL}
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        with base.compiler(lock):
            r=base.ref.opening
            exe=r.build(Path(work),"alt" if alt else "main",r.HERE/"long.cpp",customize=customize)
        print("Compiled matched driver",flush=True)
        def one(seed):
            folder=root/str(seed)
            folder.mkdir()
            check=parent.f.ROSTER[seed][1] if seed in parent.CONTROL else 0
            line=" ".join(map(str,[seed,"test",check,*assignments[seed]]))+"\n"
            with (folder/"windows").open("xb") as out,(folder/"receipts").open("xb") as log:
                subprocess.run([exe,folder/"prefix"],text=True,input=line,stdout=out,stderr=log,check=True)
            for frame in folder.glob("prefix*"):
                compressed=frame.with_name(frame.name+".z")
                with compressed.open("xb") as dst:
                    dst.write(zlib.compress(frame.read_bytes(),1))
                frame.unlink()
            print("finished",seed,flush=True)
        list(pool.map(one,assignments))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("--jobs",type=int,default=3,choices=range(1,20))
    cli.add_argument("--alt",action="store_true")
    cli.add_argument("--lock",type=Path)
    args=cli.parse_args()
    launch(args.raw,args.jobs,args.alt,args.lock)
