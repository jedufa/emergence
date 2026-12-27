"""Technical replay with reverse copy order and direct temporary history substitution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.opening import run as opening
from examples.research.duet.experience.opening.gradual import audit
from examples.research.duet.experience.origin_link.no_new import measure, run, verify
from examples.research.duet.experience.upkeep.run import require


def alternate(cu,level,directory,alt):
    require(alt,"use independent mate eligibility")
    run.customize(cu,level,directory,alt)
    path = directory/"long.cpp"
    path.write_text(opening.replace(path,path.read_text(),'{"frozen","third","fourth"}',
                                    '{"fourth","third","frozen"}'))
    # Change one position in a private history and call plain reconstruction.
    # This leaves the actual balances and persistent hidden state untouched.
    path = directory.parent/"growth/field.hpp"
    path.write_text(opening.replace(path,path.read_text(),
        "h.replay(net,env.bound,val,test.keep,test.replace,x,test.pad);",
        """assert((test.replace==3 || test.replace==4) && !test.pad && test.keep==128);
                const int target=(h.age-test.replace)%128;
                auto comparison=h;
                comparison.value[target]=h.value[(target+1)%128];
                comparison.replay(net,env.bound,val,128);"""))


def one(exe,seed,wanted,hashes):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"prefix.raw"
        src = subprocess.check_output([exe,path],input=f"{seed} pool128 2400\n",text=True,
                                      stderr=subprocess.PIPE)
        prefix = sha256(path.read_bytes()).hexdigest()
        observed = [[prefix,*r] for r in csv.reader(src.splitlines())]
        pos = run.HEADER.index("phase")
        actual = [(r[pos],int(r[pos+1])) for r in observed]
        expected = [(p,i) for p in ("source","fourth","third","frozen","hard")
                    for i in range(1,25 if p=="source" else 5)]
        require(actual==expected,"incorrect branch order")
        table = dict(zip(actual,observed))
        require([table[k] for k in run.SPEC]==wanted,"alternate replay mismatch")
        frames = {p.name.split(".")[-1]:sha256(p.read_bytes()).hexdigest()
                  for p in Path(work).glob("prefix.raw.*")}
        require(hashes==frames,"alternate native frame mismatch")
    return seed


def compare(indices,jobs):
    selected = {run.SEEDS[i] for i in indices}
    require(len(selected)==len(indices),"duplicate index")
    raw = verify.reader(audit.join(verify.DATA,run.HEADER),run.HEADER)
    records = {}
    for seed in run.SEEDS:
        rows = measure.restore(raw)
        if seed in selected:
            measure.validate(seed,rows)
            records[seed] = rows
    states = {seed:{} for seed in selected}
    with (verify.DATA/"states.csv").open(newline="") as src:
        for v in csv.DictReader(src):
            seed = int(v["seed"])
            if seed in selected:
                states[seed][v["phase"]] = v["sha256"]
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe = opening.build(Path(work),"alt",opening.HERE/"long.cpp",customize=alternate)
        futures = [pool.submit(one,exe,s,records[s],states[s]) for s in records]
        for task in futures:
            print("Matched all 40 windows and all available frame digests for",task.result(),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("indices",nargs="+",type=int,metavar="INDEX")
    cli.add_argument("--jobs",type=int,default=2)
    args = cli.parse_args()
    if args.jobs<1 or any(i not in range(1024) for i in args.indices):
        cli.error("need positive worker count and indices in 0..1023")
    compare(args.indices,args.jobs)
