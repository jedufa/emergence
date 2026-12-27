"""Five extensions of the exceptional C-replaced history from its original founders."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.filters.inheritance.outputs import run as base
from examples.research.duet.experience.upkeep.run import require

SEED=3869184017
FIELD=3820034805
FIELDS=[FIELD]+[3790000049+9721*i for i in range(3)]
MODES=("baseline","F_to_E","D_to_E","both_to_E","older_to_B")
PROBES=[f"{label}_{key}" for label in MODES[1:] for key in ("scores","choices","gather","rest")]
EXTRA=["available","different_age","older_scores","samples",*PROBES]
HEADER=["field","variant","prefix",*EXTRA,*base.HEADER[1:]]


def customize(cu,level,directory,alternate):
    base.customize(cu,level,directory,alternate)
    main=directory/"long.cpp"
    body,rest=main.read_text().split("    unsigned key;",1)
    require("return count==5" in rest,"original driver")
    body+=(HERE/"paths.cpp").read_text()
    replace=base.ref.opening.replace
    body=replace(main,body,"struct LongWatch : Watch {",
                 '#include "../filters/inheritance/outputs/older/ages.hpp"\nstruct LongWatch : Watch {')
    body=replace(main,body,"Partition audit; int subset{};","Older audit; int subset{},variant{-1};")
    body=replace(main,body,"w.audit=Partition{};","w.audit=Older{}; w.audit.variant=w.variant;")
    main.write_text(replace(main,body,"    w.audit.emit();",
                           "    std::cout<<env.seed<<','<<w.variant<<','; w.audit.emit();"))
    path=directory.parent/"growth/field.hpp"
    site="                q.altered+=!std::equal(adj,adj+kActions,dest);"
    text=replace(path,path.read_text(),site,site+"""
                if constexpr (requires { observer.audit.change(net,h,z.env.gain,env.bound,dest); })
                    observer.audit.change(net,h,z.env.gain,env.bound,dest);""")
    site="        if constexpr (requires { observer.charge(z,key,score); })\n            observer.charge(z,key,score);"
    text=replace(path,text,site,"""        bool direct=false;
        if constexpr (requires { observer.audit.variant; }) {
            direct=observer.audit.variant==0 && tick%19==7;
            if (direct) {
                assert(!audit && !mutate && test.replace==3);
                alignas(64) std::uint8_t local[kStateBytes];
                std::memcpy(local,w.row,kStateBytes);
                for (int i=0;i<kSites;++i)
                    (void)update_site(local,i,tick,key,memory::mask & ~kMutation,nullptr,false);
                for (int j=0;j<kCapacity;++j) if (site[j]>=0)
                    expected[j]=observer.audit.probe(z,j,local,key,score+j*kActions);
            }
        }
"""+site)
    site="                if (audit) {\n                    assert(expected[j]==actions[j]);"
    path.write_text(replace(path,text,site,"                if (direct) assert(expected[j]==actions[j]);\n"+site))


def groups(alt):
    return [[FIELD]] if alt else [FIELDS[:2],FIELDS[2:]]


def launch(root,jobs,alt=False):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=base.ref.opening.build(Path(work),"alt" if alt else "main",base.ref.opening.HERE/"long.cpp",
                                   customize=customize)
        def one(fields):
            folder=root/str(fields[0])
            folder.mkdir()
            line=" ".join(map(str,[SEED,*fields]))+"\n"
            with (folder/"windows").open("xb") as out,(folder/"receipts").open("xb") as log:
                subprocess.run([exe,folder/"prefix"],text=True,input=line,stdout=out,stderr=log,check=True)
            print("finished",fields,flush=True)
        list(pool.map(one,groups(alt)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw",type=Path)
    cli.add_argument("--jobs",type=int,default=2,choices=(1,2))
    cli.add_argument("--alt",action="store_true")
    args=cli.parse_args()
    launch(args.raw,args.jobs,args.alt)
