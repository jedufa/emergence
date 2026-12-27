"""Common challenge after changing the energy needed for mating."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.upkeep import run

SEEDS = [3920000071 + 12763*i for i in range(32)]
ARMS = ("40","60","90")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=3)
    args = cli.parse_args()
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool:
        exe = run.build(Path(tmp),src=HERE/"world.cpp")
        def one(case):
            output = subprocess.check_output([exe],input="%s %s\n"%case,text=True)
            rows = output.splitlines()
            run.require(len(rows)==32 and all(len(r.split(","))==len(run.HEADER) for r in rows),
                        "damaged output")
            return output
        with args.out.open("x") as f:
            print(",".join(run.HEADER),file=f)
            for i, raw in enumerate(pool.map(one,product(SEEDS,ARMS)),1):
                print(raw,file=f,flush=True,end="")
                if i%3==0:
                    print(f"{i}/{len(SEEDS)*len(ARMS)} in {time.monotonic()-start:.1f}s",flush=True)


if __name__=="__main__":
    main()
