"""Generate new paired histories with the unmodified host kernel in a disposable tree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.opening import run as opening
from examples.research.duet.experience.origin_link.no_new import origins
from examples.research.duet.experience.upkeep.run import require

SEEDS = [3950000034 + 16249*i for i in range(512)]
ARMS = ("blank","copy","random")
FORK = ("normal","third","remove")
MEASURES = "active ticks decisions births paid altered".split()
LABELS = "prefix entry normal third remove".split()
HEADER = ("seed mode at2400 at4800 ticks decisions births paid growths eligible populated "
          "placed inherited lost checks first_mark first_inherited first_open active width deep "
          "probes changes carriers marks").split() + [
    b+"_"+name for b in FORK for name in MEASURES] + [n+"_sha256" for n in LABELS]


def check_keys(archive=None):
    seen = origins.recent() | set(origins.run.SEEDS)
    if archive:
        seen.update(origins.historical(archive))
    for path in HERE.parent.rglob("*.csv"):
        if HERE in path.parents:
            continue
        with path.open(newline="") as src:
            rows = csv.reader(src)
            cols = [i for i,k in enumerate(next(rows,[])) if set(k.split("_")) &
                    {"seed","origin","key","field","next","future"}]
            if cols:
                for r in rows:
                    seen.update(int(r[i]) for i in cols if i < len(r) and r[i].isdigit())
    require(len(set(SEEDS))==512 and not seen.intersection(SEEDS),"key reuse")
    print("Distinct assigned starts against",len(seen),"keys and identifiers",flush=True)


def build(root,alt=False):
    return opening.build(root,"alt" if alt else "main",source=HERE/"world.cpp")


def one(exe,seed,mode):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"state"
        result = subprocess.run([exe,path],input=f"{seed} {mode}\n",capture_output=True,text=True)
        require(not result.returncode,f"{seed} {mode} exited {result.returncode} {result.stderr[-300:]}")
        row, = csv.reader(result.stdout.splitlines())
        require(row[:2]==[str(seed),str(mode)] and len(row)==len(HEADER)-len(LABELS),"driver schema")
        for suffix in ("",".entry",".0",".1",".2"):
            frame = Path(str(path)+suffix).read_bytes()
            require(len(frame)>=265472,"missing frame")
            row.append(sha256(frame).hexdigest())
        return row


def run(exe,out,keys,jobs,resume=False):
    start = time.monotonic()
    done = 0
    if resume:
        with out.open(newline="") as src:
            rows = csv.reader(src)
            require(next(rows)==HEADER,"resume schema")
            for row in rows:
                require(len(row)==len(HEADER) and tuple(map(int,row[:2]))==keys[done],"partial record")
                done+=1
    with out.open("a" if resume else "x",newline="") as dst, ThreadPoolExecutor(jobs) as pool:
        write = csv.writer(dst,lineterminator="\n").writerow
        if not resume:
            write(HEADER)
        for i,row in enumerate(pool.map(lambda key:one(exe,*key),keys[done:]),done+1):
            write(row)
            dst.flush()
            if i%12==0 or i==len(keys):
                print(f"{i}/{len(keys)} in {time.monotonic()-start:.1f}s",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--jobs",type=int,default=4)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--stop",type=int,default=len(SEEDS))
    parser.add_argument("--exe",type=Path,help="reuse an existing locally built executable")
    opts = parser.parse_args()
    require(opts.jobs>0 and 0<=opts.start<opts.stop<=len(SEEDS),"range")
    check_keys(opts.archive)
    keys = [(s,m) for s in SEEDS[opts.start:opts.stop] for m in range(3)]
    with tempfile.TemporaryDirectory() as work:
        run(opts.exe.resolve() if opts.exe else build(Path(work)),opts.out,keys,opts.jobs,opts.resume)


if __name__=="__main__":
    main()
