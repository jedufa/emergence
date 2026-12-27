"""CPU solo histories. A measurement invocation never launches a test field."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import fcntl
from pathlib import Path
import subprocess
import sys
import tempfile
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.origin_link.no_new import origins, run as ref
from examples.research.duet.experience.filters.inheritance.outputs.older.ties import run as earlier
from examples.research.duet.experience.upkeep.run import require

PANELS=ref.HERE,ref.HERE.parent/"independent"
OPERATIONS=("D","C")
MODES=("control","D_all","D_tie","D_unequal","C_all","C_tie","C_unequal")
COUNTS=("eligible","input","scores","actions","to_food","to_rest")
PROBES=[f"{op}_{k}" for op in OPERATIONS for k in [
    *(f"{group}_{label}" for group in ("tie","other") for label in COUNTS),
    "neither","other_only","tie_only","both"]]
EXTRA=["field","mode","tie_possible","other_possible","sampled",*PROBES]
HEADER=[*EXTRA,*ref.HEADER]


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def roster():
    seen=origins.recent() | set(ref.SEEDS) | set(earlier.FIELDS)
    selected=[]
    for panel,label in zip(PANELS,("hard","alive72000")):
        rows=read(panel/"data/origins.csv")
        keys=[int(r["seed"]) for r in rows if int(r[label])]
        require(len(rows)==1024 and len(keys)==10,"original selection")
        selected.extend(keys)
    require(len(set(selected))==20 and earlier.old.SEED in selected,"original exception")
    selected.remove(earlier.old.SEED)
    keys=[3905000021+7919*i for i in range(4*19)]
    require(len(set(keys))==76 and not set(keys)&seen,"field overlap")
    return {seed:keys[4*i:4*i+4] for i,seed in enumerate(sorted(selected))}


def customize(cu,level,directory,alternate):
    ref.customize(cu,level,directory,alternate)
    main=directory/"long.cpp"
    body=main.read_text().split("int main(int argc,char** argv) {")
    require(len(body)==2,"driver")
    body="#include <unordered_map>\n"+body[0]+(HERE/"paths.cpp").read_text()
    replace=ref.opening.replace
    def change(before,after):
        nonlocal body
        body=replace(main,body,before,after)
    change("struct LongWatch : Watch {",("#define COPY_RING\n" if alternate else "")+
           '#include "../natural_ties/gate.hpp"\nstruct LongWatch : Watch {')
    change("NoNew audit;","Natural audit; int mode{-1};")
    change("w.audit=NoNew{};","w.audit=Natural{}; w.audit.mode=w.mode;")
    change("} else test.inspect=true;",'} else test.inspect=phase!="frozen";')
    change("    std::cout<<native","    std::cout<<env.seed<<','; w.audit.emit();\n    std::cout<<native")
    main.write_text(body)
    field=directory.parent/"growth/field.hpp"
    site="            int constant=test.constant;"
    body=replace(field,field.read_text(),site,"""
            if constexpr (requires { observer.audit.intervene(net,h,z.env.gain,dest); }) {
                assert(!test.replace && test.keep==128 && test.constant==32 && env.bound==limit);
                q.altered+=observer.audit.intervene(net,h,z.env.gain,dest);
            }
"""+site)
    site="        if constexpr (requires { observer.charge(z,key,score); })\n            observer.charge(z,key,score);"
    body=replace(field,body,site,"""        bool direct=false;
        if constexpr (requires { observer.audit.mode; }) {
            direct=observer.audit.mode==-2 && tick%5==2;
            if (direct) {
                assert(!audit && !mutate);
                alignas(64) std::uint8_t local[kStateBytes];
                std::memcpy(local,w.row,kStateBytes);
                for (int i=0;i<kSites;++i)
                    (void)update_site(local,i,tick,key,memory::mask & ~kMutation,nullptr,false);
                for (int j=0;j<kCapacity;++j) if (site[j]>=0)
                    expected[j]=observer.audit.probe(z,j,local,key,score+j*kActions,poison[site[j]]);
            }
        }
"""+site)
    site="                if (audit) {\n                    assert(expected[j]==actions[j]);"
    field.write_text(replace(field,body,site,"                if (direct) assert(expected[j]==actions[j]);\n"+site))


@contextmanager
def compiler(lock):
    if not lock:
        yield
    else:
        with lock.open("a") as out:
            fcntl.flock(out,fcntl.LOCK_EX)
            yield


def launch(root,phase,jobs,alt=False,lock=None):
    assignments=roster()
    if alt:
        assignments={key:assignments[key] for key in list(assignments)[::9][:2]}
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        with compiler(lock):
            exe=ref.opening.build(Path(work),"alt" if alt else "main",ref.opening.HERE/"long.cpp",
                                  customize=customize)
        print("Compiled",phase,flush=True)
        def one(seed):
            folder=root/str(seed)
            folder.mkdir()
            fields=assignments[seed][:1] if phase=="measure" else assignments[seed][1:]
            line=" ".join(map(str,[seed,phase,*fields]))+"\n"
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
    cli.add_argument("phase",choices=("measure","test"))
    cli.add_argument("raw",type=Path)
    cli.add_argument("--jobs",type=int,default=3,choices=range(1,20))
    cli.add_argument("--alt",action="store_true")
    cli.add_argument("--lock",type=Path,help="optional shared file for serializing compilation")
    args=cli.parse_args()
    launch(args.raw,args.phase,args.jobs,args.alt,args.lock)
