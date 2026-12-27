"""S2400 with all mutation switches disabled only in three private continuations."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import zlib

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.opening import follow, run as opening
from examples.research.duet.experience.upkeep.run import require

SEEDS = [3860000059 + 9791*i for i in range(1024)]
CONTROL = SEEDS[::64]
ARM = "S2400"
EXTRA = ["native_mutations","checked_copies","eligible_age","unequal_readings"]
HEADER = ["prefix",*EXTRA,*follow.HEADER[1:]]
FROZEN = ("frozen","third","fourth")
PHASES = ("source",*FROZEN,"hard")
SPEC = [(p,i) for p in PHASES for i in range(1,25 if p=="source" else 5)]
MUTATION = ("native_mutations","point_changes","additions","deletions","up_attempts","down_attempts")


def customize(cu,level,directory,alternate):
    """Modify only the temporary copy. All simulation calls still use growth::play."""
    path = directory/"long.cpp"
    src = path.read_text()
    def change(before,after):
        nonlocal src
        src = opening.replace(path,src,before,after)
    change("struct LongWatch : Watch {",'''#include "../origin_link/no_new/inherit.hpp"
struct LongWatch : Watch {
    NoNew audit;''')
    change("Watch::birth(z,j,e,key);","Watch::birth(z,j,e,key); audit.observe_birth(z,j,e,key);")
    change('if (phase=="short") {\n        test.keep=2;\n        test.pad=true;',
           'if (phase=="fourth") {\n        test.replace=4;\n        test.from=3;')
    change("    const auto c=play(z,env,",'''    w.audit=NoNew{};
    w.audit.frozen=!mild && phase!="hard";
    const auto before=z.w.header()[kMutationCount];
    const auto c=play(z,env,''')
    change("384,true,test,w);",'''384,!w.audit.frozen,test,w);
    const auto native=z.w.header()[kMutationCount]-before;
    if (w.audit.frozen)
        assert(!native && w.audit.verified==2*c.births && !c.changes.additions &&
               !c.changes.deletions && !c.changes.point_changes &&
               !c.changes.up_attempts && !c.changes.down_attempts);
    assert(c.altered<=w.audit.different_reading && w.audit.different_reading<=w.audit.eligible);
    std::cout<<native<<','<<w.audit.verified<<','<<w.audit.eligible<<','<<w.audit.different_reading<<',';''')
    change('{"short","third"}','{"frozen","third","fourth"}')
    change("    w.pool=false;",'''    auto save=[&](Arena& world,const std::string& phase) {
        if (!world.live()) return;
        auto* frame=std::fopen((std::string(argv[1])+"."+phase).c_str(),"wbx");
        assert(frame);
        boundary(world,frame,frame);
        if (std::fclose(frame)) std::abort();
    };
    save(*z,"source");
    w.pool=false;''')
    change('env,phase,i,nullptr);','env,phase,i,nullptr);\n        save(*copy,phase);')
    change('env,"hard",i,out);','env,"hard",i,out);\n    save(*z,"hard");')
    path.write_text(src)
    path = directory.parent/"growth/field.hpp"
    where = "                    x=h.back(test.from);"
    path.write_text(opening.replace(path,path.read_text(),where,where+"""
                    if constexpr (requires { observer.audit.restriction(h,test); })
                        observer.audit.restriction(h,test);"""))


def build(path):
    return opening.build(path,source=opening.HERE/"long.cpp",customize=customize)


def simulate(exe,key,work,snapshots):
    seed,name = key
    arm,duration = follow.config(name)
    prefix = work/"prefix.raw"
    result = subprocess.run([exe,prefix],input=f"{seed} {arm} {duration}\n",text=True,capture_output=True)
    require(not result.returncode,f"{seed} failed {result.returncode} {result.stderr[-500:]}")
    digest = sha256(prefix.read_bytes()).hexdigest()
    rows = [[digest,*row] for row in csv.reader(result.stdout.splitlines())]
    require(len(rows)==len(SPEC),"history size")
    for row,(phase,i) in zip(rows,SPEC):
        require(len(row)==len(HEADER) and row[HEADER.index("seed"):HEADER.index("start")]==
                [str(seed),arm,phase,str(i)],"wrong identity")
        if i==(24 if phase=="source" else 4):
            path = work/("prefix.raw."+phase)
            require(path.exists()==bool(int(row[HEADER.index("active")])),"frame presence")
            if path.exists():
                (snapshots/f"{seed}.{phase}.z").write_bytes(zlib.compress(path.read_bytes()))
    return rows,[]


def launch(root,jobs,keys=SEEDS):
    root.mkdir(parents=True)
    snapshots = root/"snapshots"
    snapshots.mkdir()
    def one(exe,key,path):
        return simulate(exe,key,path,snapshots)
    follow.run(root/"panel.csv",[(k,ARM) for k in keys],jobs,compile_study=build,simulate=one,header=HEADER)
    checks = [(k,ARM) for k in keys if k in CONTROL]
    if checks:
        follow.run(root/"control.csv",checks,min(jobs,4))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=8)
    cli.add_argument("--index",type=int,choices=range(1024),metavar="0..1023")
    args = cli.parse_args()
    if args.jobs<1:
        cli.error("positive worker count required")
    launch(args.out,args.jobs,SEEDS if args.index is None else [SEEDS[args.index]])
