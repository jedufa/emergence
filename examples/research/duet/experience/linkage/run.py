"""CPU continuations from verified no-new-mutation frames. Uses no installed packages."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.origin_link.no_new import origins, run as ref
from examples.research.duet.experience.origin_link.trace import NATIVE_BYTES
from examples.research.duet.experience.upkeep.run import require

PRIOR=ref.HERE/"data"
ARMS=("whole","rare","rows","block")
DOSE="eligible joint switched changed loci copies mosaics expressed audited_children scores choices food".split()
COMMON=["exposure","paid","third_paths",*ref.HEADER[ref.HEADER.index("ticks"):]]
HEADER=["seed","field","arm","part","checked_copies",*DOSE,*COMMON]
STATE="seed field arm native_sha256 bytes sha256".split()


def read(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def fields(seed):
    i=ref.SEEDS.index(seed)
    return [3941000063+1879*(4*i+j) for j in range(4)]


def schedule(seed):
    return [(f,arm) for f in [seed,*fields(seed)] for arm in (ARMS+("silent",) if f==seed else ARMS)]


def sources(archive=None):
    seen=origins.recent() | set(ref.SEEDS)
    if archive:
        seen.update(origins.historical(archive))
    keys={k for seed in ref.SEEDS for k in fields(seed)}
    require(len(keys)==4096 and not seen&keys,"food keys overlap")
    old=read(PRIOR/"origins.csv")
    require([int(r["seed"]) for r in old]==ref.SEEDS,"founders")
    active=[int(r["seed"]) for r in old if int(r["at57600"])]
    states={int(r["seed"]):r["sha256"] for r in read(PRIOR/"states.csv") if r["phase"]=="source"}
    require(list(states)==active and len(active)==243,"source membership")
    return states


def build(exe,alternate=False):
    flags=["-O2","-DROW_REFERENCE","-ftrivial-auto-var-init=pattern"] if alternate else ["-O3"]
    subprocess.run(["g++","-std=c++20","-DDUET_UNITS=2","-fno-strict-aliasing",*flags,
                    HERE/"experiment.cpp","-o",exe],check=True)


def simulate(exe,seed,snapshots,digest):
    raw=zlib.decompress((snapshots/f"{seed}.source.z").read_bytes())
    require(sha256(raw).hexdigest()==digest,f"bad source for {seed}")
    with tempfile.TemporaryDirectory() as work:
        entry=Path(work)/"entry"
        entry.write_bytes(raw)
        out=Path(work)/"boundaries"
        keys=[seed,seed,*fields(seed)]
        p=subprocess.run([exe,entry,out],input=" ".join(map(str,keys))+"\n",text=True,capture_output=True)
        require(not p.returncode,f"{seed} exit {p.returncode} {p.stderr[-500:]}")
        sizes=[tuple(map(int,line.split())) for line in p.stderr.splitlines()]
        require(len(sizes)==22 and all(a==b for a,b in sizes),"boundary offsets")
        states=[]
        with out.open("rb") as src:
            require(sizes[0][0]==len(raw) and src.read(len(raw))==raw,"entry round trip")
            for (f,arm),(end,_) in zip(schedule(seed),sizes[1:],strict=True):
                blob=src.read(end-src.tell())
                require(src.tell()==end and len(blob)>=NATIVE_BYTES,"short boundary")
                states.append([seed,f,arm,sha256(blob[:NATIVE_BYTES]).hexdigest(),len(blob),
                               sha256(blob).hexdigest()])
            require(not src.read(1),"trailing boundary")
        rows=list(csv.reader(p.stdout.splitlines()))
        require(all(len(r)==len(HEADER) and int(r[0])==seed for r in rows),"window format")
        require([(int(r[1]),r[2]) for r in rows if r[3]=="1"]==schedule(seed),"missing branch")
        return rows,states


def launch(exe,snapshots,destination,jobs,selection,sources):
    destination.mkdir(parents=True)
    start=time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        tasks={pool.submit(simulate,exe,k,snapshots,sources[k]):k for k in selection}
        for i,job in enumerate(as_completed(tasks),1):
            seed=tasks[job]
            for header,rows,name in zip((HEADER,STATE),job.result(),("windows","states"),strict=True):
                with (destination/f"{seed}.{name}.csv").open("x",newline="") as out:
                    writer=csv.writer(out,lineterminator="\n")
                    writer.writerow(header)
                    writer.writerows(rows)
            print(i,"/",len(tasks),seed,round(time.monotonic()-start,1),flush=True)


def controls(pool,folder):
    selected=set(list(pool)[::64])
    for seed in pool:
        rows=read(folder/f"{seed}.windows.csv")
        last={r["arm"]:bool(int(r["active"])) for r in rows if int(r["field"])==seed}
        if last["whole"]!=last["rows"]:
            selected.add(seed)
    return sorted(selected)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshots",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--archive",type=Path,help="earlier archive data for the key check")
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--exe",type=Path,help="use a build already compiled with the chosen flags")
    which=cli.add_mutually_exclusive_group()
    which.add_argument("--reference",type=Path,help="path to main run, to repeat fixed controls")
    which.add_argument("--index",type=int,choices=range(1024),metavar="0..1023",help="original founder index")
    args=cli.parse_args()
    require(args.jobs>0,"positive worker count")
    source=sources(args.archive)
    keys=list(source)
    if args.reference:
        keys=controls(source,args.reference)
    if args.index is not None:
        keys=[ref.SEEDS[args.index]]
        require(keys[0] in source,"extinct before entry")
    with tempfile.TemporaryDirectory() as temp:
        exe=args.exe.resolve() if args.exe else Path(temp)/"simulate"
        if not args.exe:
            build(exe,args.reference is not None)
        launch(exe,args.snapshots,args.out,args.jobs,keys,source)


if __name__=="__main__":
    main()
