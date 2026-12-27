"""Replay all 96 pairs from zero, including six futures for every source."""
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
from examples.research.duet.experience.fertility.run import FRESH
from examples.research.duet.experience.upkeep import analyze as a, run

CASES = [(s,r) for s in FRESH for r in ("40","60")]
HEADER = ["future", *a.HEADER]
PREVIOUS = "4927bdfefa9e71f34ebdae0c95bb14c226d054ac60760869351c1a14942a6c7d"
SPEC = [(p,i) for p,n in (("source",24),("short",4),("hard",4),("low",4)) for i in range(1,n+1)]


def validate(key,rows):
    a.require(len(rows)==48 and [r[0] for r in rows]==["source"]*24+["60"]*12+["40"]*12,
              "history or future count")
    result = {}
    for i, future in ((24,"60"),(36,"40")):
        v = a.validate(*key,[r[1:] for r in rows[:24]+rows[i:i+12]],spec=SPEC)
        a.require(not any(x["paid"] for x in v.values()), "storage fee")
        result[future] = v
    return result


def read(panel):
    prior = sha256((",".join(a.HEADER)+"\n").encode())
    data = {}
    with panel.open(newline="") as src:
        reader = csv.reader(src)
        a.require(next(reader,None)==HEADER,"future header")
        for key in CASES:
            rows = [next(reader,[]) for _ in range(48)]
            a.require(all(len(r)==len(HEADER) for r in rows),"truncated futures")
            data[key] = validate(key, rows)
            for row in rows[:32]:
                prior.update((",".join(row[1:])+"\n").encode())
        a.require(next(reader,None) is None,"trailing data")
    a.require(prior.hexdigest()==PREVIOUS,"mismatch with prior 96 pairs")
    return data


def run_cases(path,jobs):
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = run.build(Path(work),src=HERE/"futures.cpp")
        def one(case):
            output = subprocess.check_output([exe],input="%s %s\n"%case,text=True)
            validate(case,list(csv.reader(output.splitlines())))
            return output
        with path.open("x") as out:
            print(",".join(HEADER),file=out)
            for i,raw in enumerate(pool.map(one,CASES),1):
                print(raw,file=out,end="",flush=True)
                if i%4==0:
                    print(f"{i}/{len(CASES)} in {time.monotonic()-start:.1f}s",flush=True)
    read(path)
    print("Every original observation reproduced.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("--jobs",type=int,default=5)
    args = cli.parse_args()
    run_cases(args.panel,args.jobs)
