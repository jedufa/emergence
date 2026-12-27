"""Paired temporal agreement study with exhaustive individual checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
if __package__:
    from . import panel, pressure
else:
    import panel, pressure

N = 96
PROFILES = (1,7,9,12)
HEADER = pressure.HEADER[:5]+pressure.HEADER[6:]+["decodes","any","all","bins","active","widest"]
SHIFTS = "a1 a3 b0 b2".split()
EXTRA = ["cut_probe","noise_a","noise_b","cut"]+SHIFTS+["reset_probe","reset"]


def seeds(i):
    return 1030000021+2129*i,1040000033+2161*i,1-2*(i%2),1-2*((i//2)%2)


def layout(act):
    return [(-1,k) for k in ("warm","second","third","hard","probe")] + [
        (cost,k) for cost in [0,2] for k in "extend1 extend2 extend3 probe free intact".split()
    ]+([(2,k) for k in EXTRA] if act==9 else [])


ORDER = [(act,cost,k) for act in PROFILES for cost,k in layout(act)]


def validate(key,rows):
    act=key[-1]
    if act not in PROFILES or len(rows)!=len(layout(act)):
        raise ValueError("incomplete case")
    for row,(cost,label) in zip(rows,layout(act)):
        if len(row)!=len(HEADER) or row[:7]!=list(map(str,(*key,cost,label))):
            raise ValueError("unexpected identity")
        x=dict(zip(HEADER[7:],map(int,row[7:])))
        cells=("gg","gb","bg","bb")
        if min(x.values())<0 or x["alive"]>512 or x["breeders"]>x["births"] or (
            x["decisions"]!=sum(x[j] for j in cells) or any(x["g"+j]>x[j] for j in cells)
            or x["good"]+x["bad"]>sum(x["g"+j] for j in cells) or 2*x["births"]>x["decisions"]
            or not x["good"]<=x["earned"]<=7*x["good"] or not x["bad"]<=x["lost"]<=7*x["bad"]):
            raise ValueError("invalid totals")
        if label.endswith("probe"):
            if (x["alive"]!=256 or any(map(int,row[8:24])) or sum(map(int,row[24:40]))!=panel.DEN or
                not x["all"]<=x["any"]<=x["decodes"]<=256 or x["active"]>256 or not 1<=x["widest"]<=2401
                or not x["any"]+6*x["all"]<=x["bins"]<=6*x["any"]+x["all"]
                or not x["all"]<=x["majority"]<=256 or not 57*x["majority"]<=x["mask9"]<=56*(256+x["majority"])
                or x["mask9"]<16*x["bins"]):
                raise ValueError("invalid probe")
            if label=="cut_probe" and (x["decodes"] or x["mask9"]):
                raise ValueError("delayed response after cut")
            if label=="reset_probe" and x["active"]:
                raise ValueError("activation reset failed")
        elif any(map(int,row[24:])):
            raise ValueError("unexpected probe")
        if label in ["free","intact"]+EXTRA and x["mutations"]:
            raise ValueError("recipient mutation")
    return rows


def run(output,jobs,keys):
    with tempfile.TemporaryDirectory() as tmp:
        exe={}
        for act in PROFILES:
            exe[act]=Path(tmp)/str(act)
            subprocess.run(panel.FLAGS+[f"-DDUET_ACTIVATION={act-1}","-DDUET_UNITS=4",
                            Path(__file__).with_suffix(".cpp"),"-o",exe[act]],check=True)
        def one(key):
            text=subprocess.check_output([exe[key[4]]],input=" ".join(map(str,key[:4]))+"\n",text=True)
            return validate(key,list(csv.reader(text.splitlines())))
        with ThreadPoolExecutor(jobs) as pool, output.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one,[(*key,act) for key in keys for act in PROFILES]):
                writer.writerows(batch)
                f.flush()


def load(path):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader)!=HEADER:
            raise ValueError("unexpected header")
        rows=list(reader)
    m=len(ORDER)
    if len(rows)!=m*N:
        raise ValueError("incomplete comparison")
    offset=0
    for i in range(N):
        for act in PROFILES:
            end=offset+len(layout(act))
            validate((*seeds(i),act),rows[offset:end])
            offset=end
    return {key:{k:np.array([int(r[h]) for r in rows[i::m]]) for h,k in enumerate(HEADER) if k!="stage"}
            for i,key in enumerate(ORDER)}


def effects(data):
    def exact(act=9,cost=2,name="probe"):
        return (data[act,cost,name]["any"]>0).astype(int)
    def rate(act=9):
        return data[act,2,"probe"]["mask9"]/panel.DEN
    def breeders(name):
        return data[9,2,name]["breeders"]
    return dict(
        exact_vs_ternary=exact()-exact(1),
        exact_vs_signed=exact()-exact(12),
        exact_vs_reset=exact()-exact(name="reset_probe"),
        joint_vs_best=rate()-np.maximum(rate(1),rate(12)),
        exact_vs_free=exact()-exact(cost=0),
        exact_vs_fixed=exact()-exact(7),
        survival=(data[9,2,"intact"]["alive"]>0).astype(int)-0.5,
        cues=breeders("intact")-np.maximum(breeders("noise_a"),breeders("noise_b")),
        timing=breeders("intact")-np.maximum.reduce([breeders(k) for k in SHIFTS]),
        cut=breeders("intact")-breeders("cut"),
        reset=breeders("intact")-breeders("reset"),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    if not args.score_only:
        run(args.output,args.jobs,[seeds(i) for i in range(N)])
    results=panel.summarize(effects(load(args.output)),seed=103719,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
