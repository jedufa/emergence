"""Development screen for feedback from an individual's own energy change."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import argparse
import csv
from pathlib import Path
import tempfile
import subprocess

FLAGS=["g++","-std=c++20","-O3","-fno-strict-aliasing"]
HEADER = ("seed host length mu stage alive births breeders mutations ticks decisions "
          "bad_sites gathers risky_attempts good bad earned lost "
          "prev_neg prev_zero prev_pos after_neg after_zero after_pos contexts").split()
HEADER += [f"{s}_{t}" for s in ("neg","zero","pos") for t in (1,2,4,8,16)]
STAGES = "warm second third hard probe own blind inverted unrelated immediate delayed iid ordinary".split()


def cases():
    for i,interval,mu in product(range(4),[4,8,16,32,64],[2,8]):
        yield 1050000013+2111*i,1060000019+2179*i,interval,mu


def validate(key,rows,stages=STAGES):
    if len(rows)!=len(stages):
        raise ValueError("incomplete case")
    for row,k in zip(rows,stages):
        if len(row)!=len(HEADER) or row[:5]!=list(map(str,(*key,k))):
            raise ValueError("unexpected identity")
        x=dict(zip(HEADER[5:],map(int,row[5:])))
        if min(x.values())<0 or x["alive"]>512 or x["breeders"]>x["births"] or (
            x["decisions"]!=sum(map(int,row[18:21])) or x["gathers"]!=sum(map(int,row[21:24]))
            or any(int(a)>int(b) for a,b in zip(row[21:24],row[18:21]))
            or not x["bad"]<=x["risky_attempts"]<=min(x["bad_sites"],x["gathers"])
            or x["good"]>x["gathers"]-x["risky_attempts"] or x["bad_sites"]>x["decisions"]
            or not x["good"]<=x["earned"]<=7*x["good"] or not x["bad"]<=x["lost"]<=7*x["bad"]):
            raise ValueError("invalid totals")
        if k=="probe":
            if x["alive"]!=256 or x["contexts"]!=1792 or any(map(int,row[6:24])) or max(map(int,row[25:]))>1792:
                raise ValueError("invalid probe")
        elif any(map(int,row[24:])):
            raise ValueError("unexpected probe")
    return rows


def run(output,jobs,keys,source=Path(__file__).with_suffix(".cpp"),stages=STAGES,header=HEADER,check=validate):
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"sense"
        subprocess.run(FLAGS+[source,"-o",exe],check=True)
        def one(key):
            text=subprocess.check_output([exe],input=" ".join(map(str,key))+"\n",text=True)
            return check(key,list(csv.reader(text.splitlines())),stages)
        with ThreadPoolExecutor(jobs) as pool, output.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(header)
            for batch in pool.map(one,keys):
                writer.writerows(batch)
                f.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    run(args.output,args.jobs,cases())
