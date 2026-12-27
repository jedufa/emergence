"""Independent test of waste movement from zero-weight evolution to late breeding."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
if __package__:
    from . import panel
else:
    import panel

HEADER = panel.HEADER[:4]+["path"]+panel.HEADER[9:27]+["total_waste","local","empty"]
SOURCES = ("ordinary","sink","transport")
TRAIN = "warm first add rise hard".split()
COMMON = ["native","flux","extra"]
SHIFTS = "a1 a3 b0 b2".split()
MORE = ["low","on","weaker","noise_a","noise_b","cut"]+SHIFTS
N = 96


def seeds(i):
    return 980000017+i*2111,990000019+i*2179,1-2*(i%2),1-2*((i//2)%2)


def layout():
    for path in SOURCES:
        for name in TRAIN:
            yield path,name
        for arm in COMMON+(MORE if path=="transport" else []):
            yield path,arm+"_start"
            yield path,arm


ORDER = list(layout())


def validate(key,rows):
    if len(rows)!=len(ORDER):
        raise ValueError("incomplete case")
    previous = None
    for row,(path,name) in zip(rows,ORDER):
        if len(row)!=len(HEADER) or row[:6]!=list(map(str,(*key,path,name))):
            raise ValueError("unexpected identity")
        x=dict(zip(HEADER[6:],map(int,row[6:])))
        if min(x.values())<0 or x["alive"]>512 or x["breeders"]>x["births"] or (
            x["empty"]>x["alive"] or x["local"]>x["total_waste"] or x["total_waste"]>1024*4095):
            raise ValueError("invalid totals")
        if (name not in TRAIN and name.removesuffix("_start") not in ("low","on") and x["mutations"]):
            raise ValueError("recipient mutation")
        cells=["gg","gb","bg","bb"]
        if (x["decisions"]!=sum(x[k] for k in cells) or any(x["g"+k]>x[k] for k in cells)
            or x["good"]+x["bad"]>sum(x["g"+k] for k in cells)
            or 2*x["births"]>x["decisions"] or not x["good"]<=x["earned"]<=7*x["good"]
            or not x["bad"]<=x["lost"]<=7*x["bad"]):
            raise ValueError("decision accounting")
        if name in COMMON+MORE and previous["alive"]==0 and (x["alive"] or x["decisions"]):
            raise ValueError("extinct recipient restarted")
        previous=x
    return rows


def run(output,jobs,keys):
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"recovery"
        subprocess.run(panel.FLAGS+[Path(__file__).with_suffix(".cpp"),"-o",exe],check=True)
        def one(key):
            text=subprocess.check_output([exe],input=" ".join(map(str,key))+"\n",text=True)
            return validate(key,list(csv.reader(text.splitlines())))
        with ThreadPoolExecutor(jobs) as pool, output.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one,keys):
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
        raise ValueError("incomplete recovery panel")
    for i in range(N):
        validate(seeds(i),rows[i*m:(i+1)*m])
    return {key:{k:np.array([int(r[h]) for r in rows[i::m]])
                 for h,k in enumerate(HEADER) if k not in ("path","stage")}
            for i,key in enumerate(ORDER)}


def effects(data):
    def success(arm,path="transport"):
        return (data[path,arm]["alive"]>0).astype(int)
    def late(arm):
        return data["transport",arm]["breeders"]
    return dict(
        majority=success("flux")-0.5,
        all_native=success("flux")-success("native","ordinary"),
        training=success("flux")-success("flux","ordinary"),
        recipient=success("flux")-success("native"),
        cues=late("flux")-np.maximum(late("noise_a"),late("noise_b")),
        timing=late("flux")-np.maximum.reduce([late(k) for k in SHIFTS]),
        cut=late("flux")-late("cut"),
        ongoing=success("on")-0.5,
        rate=success("low")-success("on"),
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--score-only",action="store_true")
    args=p.parse_args()
    if not args.score_only:
        run(args.output,args.jobs,[seeds(i) for i in range(N)])
    results=panel.summarize(effects(load(args.output)),seed=98321,draws=20000)
    w=csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
