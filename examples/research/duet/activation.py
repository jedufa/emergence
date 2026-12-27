"""Explore delayed agreement using four mutable unit activation genes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
import subprocess
import tempfile
if __package__:
    from . import agreement, panel
else:
    import agreement, panel

HEADER = ["activation" if k=="offsets" else k for k in agreement.HEADER]


def cases():
    for i,act,mu,arm in product(range(4),[1,2,3,4],[2,8],[0,2]):
        yield 960000017+2111*i,970000001+2161*i,1-2*(i%2),1-2*(i//2),act,mu,arm


def run(path, jobs, designs):
    with tempfile.TemporaryDirectory() as tmp:
        exe={}
        for act in (1,2,3,4):
            exe[act]=Path(tmp)/str(act)
            subprocess.run(panel.FLAGS+[f"-DDUET_ACTIVATION={act-1}","-DDUET_UNITS=4",
                            Path(__file__).with_name("agreement.cpp"),"-o",exe[act]],check=True)
        def one(key):
            params=" ".join(map(str,(*key[:4],*key[5:])))
            output=subprocess.check_output([exe[key[4]]],input=params+"\n",text=True)
            return agreement.validate(key,list(csv.reader(output.splitlines())))
        with path.open("x",newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one,designs):
                writer.writerows(batch)
                f.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    run(args.output,args.jobs,cases())
