"""Cross thresholds and charges before a common owner-paid challenge."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.carry_fresh.run import validate, SPEC, a
from examples.research.duet.experience.upkeep.run import build

SEEDS = [4100000033 + 10141*i for i in range(40)]
ARMS = ("P40","P60","S40","S60")
CASES = [(s,r) for s in SEEDS for r in ARMS]


def label(arm):
    return "own128" if arm.startswith("P") else "pool128"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=6)
    cli.add_argument("--direct", action="store_true",
                     help="apply the same debits in a temporary native kernel at -O2")
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(args.jobs) as pool:
        exe = build(Path(work),direct=args.direct,src=HERE/"world.cpp")
        def one(case):
            seed,arm = case
            request = f"{seed} {label(arm)} {arm[1:]}\n"
            raw = subprocess.check_output([exe],input=request,text=True)
            rows = list(csv.reader(raw.splitlines()))
            validate((seed,label(arm)),rows)
            return [[arm,*r] for r in rows]
        with args.out.open("x",newline="") as out:
            w = csv.writer(out,lineterminator="\n")
            w.writerow(["condition",*a.HEADER])
            for i,series in enumerate(pool.map(one,CASES),1):
                w.writerows(series)
                out.flush()
                if not i%4:
                    print(f"{i}/{len(CASES)} in {time.monotonic()-start:.1f}s",flush=True)


if __name__=="__main__":
    main()
