"""Explore the ordinary mate-eligibility threshold in independent W32 recipients."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile
if __package__:
    from . import panel
else:
    import panel

HEADER = panel.HEADER[:4]+["minimum","cleanup","time"]+panel.HEADER[10:27]+[
    "food","waste","empty","energy","eligible","total_food"]
ARMS = [(30,1),(30,4)]+[(minimum,0) for minimum in [30,31,34,38,42,46,50,54,58,60,61,64,70,80,100]]
TIMES = (200,600,1200,1800,3600)
REFERENCE = {(30,1):"intact",(30,4):"fourth",(30,0):"ordinary"}


def validate(i, rows, data, arms=ARMS):
    order = [(30,1,0)]+[(m,c,t) for m,c in arms for t in TIMES]
    if len(rows)!=len(order):
        raise ValueError("missing stage")
    for row,(m,c,t) in zip(rows,order):
        if len(row)!=len(HEADER) or row[:7]!=list(map(str,(*panel.seeds(i),m,c,t))):
            raise ValueError("wrong identity")
        x=dict(zip(HEADER[7:],map(int,row[7:])))
        if min(x.values())<0 or x["alive"]>512 or x["breeders"]>x["births"] or (
            x["empty"]>x["alive"] or x["eligible"]>x["alive"] or x["food"]>x["total_food"]):
            raise ValueError("invalid totals")
        if t and x["mutations"]:
            raise ValueError("new network mutation")
        ref = "hard" if not t else REFERENCE.get((m,c)) if t==1800 else None
        if ref and any(data[ref][k][i]!=x[k] for k in panel.HEADER[10:27]):
            raise ValueError("replay mismatch")
    return rows


def run(source, output, jobs, origins, arms=ARMS):
    data=panel.load(source)
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"reserve"
        subprocess.run(panel.FLAGS+[Path(__file__).with_suffix(".cpp"),"-o",exe],check=True)
        def one(i):
            params=" ".join(map(str,panel.seeds(i)))+"\n"+"".join(f"{m} {c}\n" for m,c in arms)
            text=subprocess.check_output([exe],input=params,text=True)
            return validate(i,list(csv.reader(text.splitlines())),data,arms)
        with ThreadPoolExecutor(jobs) as pool, output.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one,origins):
                writer.writerows(batch)
                f.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    run(args.source,args.output,args.jobs,range(16))
