"""Fresh unprepared founder histories through the restored and harsh periods."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import run as r
from examples.research.duet.experience.upkeep import analyze as a

SEEDS = [4130000069 + 10477*i for i in range(256)]
ARMS = ("P0","S0","P2400","S2400")
ROOTS = "height via any all ua ub uc ud ia ib ic id".split()
HEADER = ["prefix", *r.DIAG, *ROOTS, *r.STANDARD]
SPEC = [(p,i) for p,n in (("source",24),("short",4),("third",4),("hard",4)) for i in range(1,n+1)]
SOLO = [(phase,i) for phase,i in SPEC if phase in ("source","hard")]


def config(name):
    a.require(name in ARMS, "unknown arm")
    return ("pool128" if name[0]=="S" else "own128",int(name[1:]))


def build(path, alternate=False):
    return r.build(path,"alt" if alternate else "main",r.HERE/"long.cpp")


def one(exe, key, work, solo=False,*,level=config,header=HEADER):
    seed,name = key
    arm,duration = level(name)
    prefix = work/"prefix.raw"
    cmd = [exe,prefix]
    if solo:
        cmd.extend([work/"states.bin",work/"events.bin",work/"witness.csv"])
    result = subprocess.run(cmd, input=f"{seed} {arm} {duration}\n", text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(f"{key} failed {result.returncode} {result.stderr[-500:]}")
    digest = sha256(prefix.read_bytes()).hexdigest()
    rows = [[digest,*row] for row in csv.reader(result.stdout.splitlines())]
    spec = SOLO if solo else SPEC
    a.require(len(rows)==len(spec), "incomplete history")
    for row,(phase,i) in zip(rows,spec):
        a.require(len(row)==len(header) and row[header.index("seed"):header.index("start")]==
                  [str(seed),arm,phase,str(i)] and row[-len(r.STANDARD)]==str(duration),
                  "wrong history key")
    a.validate(seed,arm,[row[-len(a.HEADER):] for row in rows],spec=spec)
    return rows,result.stderr.splitlines()


def run(output, keys, jobs, *, compile_study=build, simulate=one, header=HEADER):
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = compile_study(Path(work))
        def task(key):
            with tempfile.TemporaryDirectory() as tmp:
                return simulate(exe,key,Path(tmp))[0]
        with output.open("x", newline="") as out:
            writer = csv.writer(out,lineterminator="\n")
            writer.writerow(header)
            for i, rows in enumerate(pool.map(task,keys),1):
                writer.writerows(rows)
                out.flush()
                if not i%4 or i==len(keys):
                    print(f"{i}/{len(keys)} histories in {time.monotonic()-start:.1f}s", flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--start",type=int,default=0,help="inclusive origin index")
    cli.add_argument("--stop",type=int,default=len(SEEDS),help="exclusive origin index")
    args = cli.parse_args()
    if args.jobs<1 or not 0<=args.start<args.stop<=len(SEEDS):
        cli.error("invalid jobs or range")
    run(args.output,[(s,a1) for s in SEEDS[args.start:args.stop] for a1 in ARMS],args.jobs)
