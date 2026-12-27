"""Explore withdrawal of supplemental clearance using 16 earlier sources."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile
if __package__:
    from . import bridge, panel
else:
    import bridge, panel

HEADER = bridge.HEADER[:4]+["arm"]+bridge.HEADER[5:]+["food","waste","empty","energy","total_waste"]
ARMS = range(9)
STAGES = "p1 p2 p3 p4 p5 p6 same intact extended noise_a noise_b extra".split()


def validate(i, rows, data):
    order = [(-1,"hard")]+[(a,k) for a in ARMS for k in STAGES]
    if len(rows)!=len(order):
        raise ValueError("missing stage")
    for row,(a,k) in zip(rows,order):
        if len(row)!=len(HEADER) or row[:6]!=list(map(str,(*panel.seeds(i),a,k))):
            raise ValueError("wrong identity")
        x=dict(zip(HEADER[6:],map(int,row[6:])))
        if min(x.values())<0 or x["alive"]>512 or x["breeders"]>x["births"] or (
            x["empty"]>x["alive"] or x["waste"]>x["total_waste"]):
            raise ValueError("invalid totals")
        if (k in STAGES[6:] or a==3) and x["mutations"]:
            raise ValueError("new network mutation")
        if a==-1 and any(data["hard"][name][i]!=x[name] for name in panel.HEADER[10:27]):
            raise ValueError("replay mismatch")
    return rows


def run(source, output, jobs):
    data=panel.load(source)
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"taper"
        subprocess.run(panel.FLAGS+[Path(__file__).with_suffix(".cpp"),"-o",exe],check=True)
        def one(i):
            params=" ".join(map(str,(*panel.seeds(i),*ARMS)))
            text=subprocess.check_output([exe],input=params+"\n",text=True)
            return validate(i,list(csv.reader(text.splitlines())),data)
        with ThreadPoolExecutor(jobs) as pool, output.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one,range(16)):
                writer.writerows(batch)
                f.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    run(args.source,args.output,args.jobs)
