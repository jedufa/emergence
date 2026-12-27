"""Controller and risk pilot on the four earlier eligibility origins only."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import csv
import subprocess
import tempfile

if __package__:
    from .compiler import build
else:
    from compiler import build

RISKS=(96,112,128,144,224)
PHASES=12
MODELS=(0,1)


def old(i):
    if i not in range(4):
        raise ValueError("use only the development cohort")
    return 1050000013+2111*i,1060000019+2179*i


def run(root,jobs):
    root.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=root.resolve()) as tmp:
        exe=build(Path(tmp),pilot=True,observe=False)
        def one(case):
            i,model,risk=case
            path=root/f"{i}-{model}-{risk}.csv"
            data=" ".join(map(str,(*old(i),model,risk,PHASES)))+"\n"
            raw=subprocess.check_output([exe],input=data,text=True)
            if len(raw.splitlines())!=PHASES+4*(PHASES//6):
                raise ValueError("incomplete case")
            with path.open("x") as f:
                f.write(raw)
        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(one,product(range(4),MODELS,RISKS)))


def score(root):
    print("model risk ticks sources frozen ongoing both late_frozen late_ongoing")
    for model,risk in product(MODELS,RISKS):
        rows=[]
        for i in range(4):
            with (root/f"{i}-{model}-{risk}.csv").open() as f:
                block=list(csv.reader(f))
            for r in block:
                if (len(r)!=42 or tuple(map(int,r[:4]))!=(*old(i),model,risk)
                        or int(r[10])!=2 or int(r[13])!=int(r[24])):
                    raise ValueError("invalid pilot record")
            rows.extend(block)
        for k in range(6,PHASES+1,6):
            def values(name,column):
                return [int(r[column]) for r in rows if int(r[4])==k and r[5]==name]
            tables=[values(name,11) for name in ("source","intact","ongoing")]
            print(model,risk,2400*k,*(sum(v>0 for v in x) for x in tables),
                  sum(all(x) for x in zip(*tables)),
                  sum(values("intact",13)),sum(values("ongoing",13)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--long",action="store_true",help="extend the ordered controller at viable risks")
    args=p.parse_args()
    if args.long:
        MODELS=(0,)
        RISKS=(112,128,144)
        PHASES=24
    if not args.score_only:
        run(args.root,args.jobs)
    score(args.root)
