"""Explore mating eligibility from the start of training on four earlier origins."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import csv
import subprocess
import tempfile
if __package__:
    from . import screen
else:
    import screen

HEADER=["rule","minimum","cutoff"]+screen.HEADER
STAGES="128 224 288 320 352 384 own blind ongoing".split()
ARMS=[(30,32),(30,64),(61,32),(61,64),(61,72),(61,96),(100,104)]


EXPENSES=[(30,32,60),(30,32,29),(31,32,30),(31,32,28),(61,64,60),(61,72,60)]


def split_cases():
    for fee in (15,19,23,27,30):
        for cutoff in (8*((2*fee)//8+1),8*((2*fee)//8+2)):
            yield 2*fee+1,cutoff,2*fee,1,fee
    for fee in (15,19,23):
        yield 2*fee+1,8*((2*fee)//8+1),2*fee,0,fee


def run(output,jobs,expense=False,split=False):
    expense=expense or split
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"eligibility"
        flags=(["-DEXPENSE"] if expense else [])+(["-DSPLIT"] if split else [])
        subprocess.run(screen.FLAGS+flags+[Path(__file__).with_suffix(".cpp"),"-o",exe],check=True)
        def one(case):
            i,rule,arm=case
            key=(1050000013+2111*i,1060000019+2179*i,8,8)
            values=(rule,*arm)
            text=subprocess.check_output([exe],input=" ".join(map(str,(*key,*values)))+"\n",text=True)
            rows=list(csv.reader(text.splitlines()))
            if any(row[:len(values)]!=list(map(str,values)) for row in rows):
                raise ValueError("unexpected treatment")
            screen.validate(key,[row[len(values):] for row in rows],STAGES)
            return rows
        with ThreadPoolExecutor(jobs) as pool, output.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            arms=[(*a,sym) for a in EXPENSES for sym in (0,1)] if expense else ARMS
            if split:
                arms=list(split_cases())
            writer.writerow(HEADER[:3]+(["credit","symmetric"] if expense else [])+
                            (["fee"] if split else [])+HEADER[3:])
            for batch in pool.map(one,product(range(4),[4,1] if split else [0,1,4],arms)):
                writer.writerows(batch)
                f.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--expense",action="store_true")
    p.add_argument("--split",action="store_true")
    args=p.parse_args()
    run(args.output,args.jobs,args.expense,args.split)
