"""Cross native and extra-memory mutation in the 512-field unchanged study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import tempfile
import subprocess
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import unedited as u, post, run as r, screen as s
from examples.research.duet.experience.origin_link.trace import require


def adapt(cu,level,opening,alt):
    post.e.shadow_adapter(cu,level,opening,alt)
    parent=opening.parent/"filters/inheritance"
    path=parent/"unedited.cpp"
    code=path.read_text()
    code=r.build.replace(path,code,"auto w=std::make_unique<Recovery>(source);",
        """struct Separate:Recovery { using Recovery::Recovery; bool memory_on{}; };
            auto w=std::make_unique<Separate>(source);
            w->memory_on=(m==0 || m==3);""")
    # 0 both, 1 native only, 2 neither, 3 memory only
    path.write_text(r.build.replace(path,code,'(m&1) ? "third":"hard"','"hard"'))
    path=opening.parent/"growth/field.hpp"
    code=path.read_text()
    code=r.build.replace(path,code,"                z.arrive(j,ev,key,mutate);",
        """                bool mem=mutate;
                if constexpr (requires { observer.memory_on; }) mem=observer.memory_on;
                z.arrive(j,ev,key,mem);""")
    code=r.build.replace(path,code,"        advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),",
        """        const auto mask_for_tick=mutate ? memory::mask : (memory::mask & ~kMutation);
        assert(bool(mask_for_tick & kMutation)==mutate);
        advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),""")
    path.write_text(r.build.replace(path,code,"1,mutate ? memory::mask : (memory::mask & ~kMutation),",
                                   "1,mask_for_tick,"))


def simulate(root,jobs):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=r.build.build(Path(work),source=HERE/"unedited.cpp",customize=adapt)
        def one(i):
            path=root/str(i)
            path.mkdir()
            with (path/"windows").open("x") as out:
                data=" ".join(map(str,[s.SEED,*([s.SEED,*u.FIELDS][i::jobs])]))+"\n"
                subprocess.run([exe,path/"prefix",path/"source",path],input=data,text=True,stdout=out,check=True)
            print("finished",i,flush=True)
        list(pool.map(one,range(jobs)))

from examples.research.duet.experience.filters.inheritance import records

MODES=("intact","native_only","frozen","memory_only")
KEYS=[s.SEED,*u.FIELDS]


def recover(raw):
    rows=[]
    for res,_,_,_ in records.results(raw,KEYS,MODES,False):
        rows.append(res)
    return records.ordered(rows,KEYS,MODES)


def audit(rows):
    records.validate(rows,KEYS,MODES)
    old=records.baseline()
    for x in rows:
        if x["arm"] in ("intact","frozen"):
            records.check_control(x,old[int(x["field"]),x["arm"]])
    for m in MODES:
        successes=[x for x in rows[4:] if x["arm"]==m and int(x["live"])]
        print(m,len(successes),sum(int(old[int(x["field"]),"intact"]["live"])>0 for x in successes))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--raw",type=Path)
    cli.add_argument("--jobs",type=int,default=5)
    cli.add_argument("--run",action="store_true")
    args=cli.parse_args()
    if args.run:
        require(args.raw is not None,"specify --raw")
        simulate(args.raw,args.jobs)
    if args.raw:
        rows=recover(args.raw)
        audit(rows)
        s.save(args.out,rows)
    else:
        audit(records.read(args.out))
