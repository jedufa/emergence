"""One cohort under connected-only, zero and delayed individual charges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.random_pair.run import KEYS, a

ARMS = ("connected","free")


def validate(seed,arm,rows):
    a.require(len(rows)==(40 if arm=="free" else 32),"row count")
    result={arm:a.validate(seed,arm,rows[:32])}
    if arm=="free":
        shared = [[r[0],"delayed",*r[2:]] for r in rows[:24]]
        result["delayed"]=a.validate(seed,"delayed",shared+rows[32:])
    return result


def run(output,jobs):
    start=time.monotonic()
    keys = [(s,n) for s in KEYS for n in ARMS]
    with tempfile.TemporaryDirectory() as work:
        exe=Path(work)/"world"
        subprocess.run(["g++","-std=c++20","-O3","-DDUET_UNITS=2","-fno-strict-aliasing",
                        HERE/"world.cpp","-o",exe],check=True)

        def episode(case):
            seed,name=case
            raw=subprocess.check_output([exe],text=True,input=f"{seed} {name}\n")
            rows=list(csv.reader(raw.splitlines()))
            validate(seed,name,rows)
            return rows

        with output.open("x",newline="") as out,ThreadPoolExecutor(jobs) as pool:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(a.HEADER)
            for i,rows in enumerate(pool.map(episode,keys),1):
                writer.writerows(rows)
                out.flush()
                if not i%16:
                    print(f"{i}/{len(keys)} in {time.monotonic()-start:.1f}s",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--jobs",type=int,default=2,choices=range(1,17))
    args=cli.parse_args()
    run(args.output,args.jobs)
