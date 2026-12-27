"""Regenerate both panels and the selected direct and tagged histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.headroom import (
    analyze as a, blank, frozen, lineage, register, run
)


def finish_primary(root, jobs):
    data = a.read(root/"panel.csv")
    seed,arm = a.selected({k:a.source(v) for k,v in data.items()})
    index = run.SEEDS.index(seed)
    print("Selected for intact replay",index,seed,arm,flush=True)
    with ThreadPoolExecutor(jobs) as pool:
        tasks = [pool.submit(run.solo,root/name,index,arm,name=="alternative")
                 for name in ("solo","alternative")]
        tasks.append(pool.submit(lineage.simulate,root))
        for task in tasks:
            task.result()
    a.analyze(root/"panel.csv",root/"res",root/"solo")


def reproduce(root, jobs):
    root.mkdir(parents=True)
    run.panel(root/"panel.csv",jobs)
    finish_primary(root,jobs)
    register.panel(root/"register",jobs)
    register.analyze(root,root/"register"/"res")
    blank.simulate(root)
    frozen.panel(root,jobs)
    frozen.analyze(root,root/"frozen"/"res")
    a.verify(root)
    print("Both panels and all selected replays verified.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="new output directory")
    cli.add_argument("--jobs",type=int,default=2,choices=range(1,17))
    args = cli.parse_args()
    reproduce(args.root,args.jobs)
