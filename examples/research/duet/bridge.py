"""Explore a gentler transition in the two- and three-tick environment."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from pathlib import Path
import tempfile
import subprocess
if __package__:
    from . import order, panel
else:
    import order, panel

HEADER = panel.HEADER[:4]+["curve"]+panel.HEADER[9:27]
COMMON = ["warm","first","add","middle"]
ARMS = ["extra","rise","hard","intact","noise_a","noise_b"]


EXTENDED = "cut a1 a3 b2 b4 swap_lags ordinary fourth".split()


def layout(curves, extended=False):
    return [(-1,k) for k in COMMON] + [(j,k) for j in curves for k in (ARMS+(EXTENDED if extended and j==3 else []))]


def validate(identity, rows, curves, reference=None, index=0, extended=False):
    schedule = layout(curves,extended)
    if len(rows) != len(schedule):
        raise ValueError("incomplete case")
    for row,(j,k) in zip(rows,schedule):
        if len(row) != len(HEADER) or row[:6]!=list(map(str, (*identity,j,k))):
            raise ValueError("wrong identity")
        x = dict(zip(HEADER[6:],map(int,row[6:])))
        if min(x.values())<0 or x["alive"]>512 or x["breeders"]>x["births"]:
            raise ValueError("invalid counts")
        if (sum(x[key] for key in ("gg","gb","bg","bb"))!=x["decisions"] or
                x["good"]+x["bad"]>sum(x["g"+key] for key in ("gg","gb","bg","bb")) or
                any(x["g"+key]>x[key] for key in ("gg","gb","bg","bb")) or
                2*x["births"]>x["decisions"] or not x["good"]<=x["earned"]<=7*x["good"]
                or not x["bad"]<=x["lost"]<=7*x["bad"]):
            raise ValueError("decision accounting")
        if k in ARMS[3:]+EXTENDED and x["mutations"]:
            raise ValueError("recipient mutation")
        if j==0 and k=="extra" and (x["alive"]!=int(rows[3][6]) or any(map(int,row[7:]))):
            raise ValueError("unexpected progress in the no-step arm")
        if reference is not None and j<=0 and k!="extra":
            if any(x[u]!=reference["far",k][u][index] for u in x):
                raise ValueError(f"mismatch on replay of origin {identity[0]} stage {k}")
    return rows


def run(path, jobs, origins, curves, reference=None, extended=False):
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"bridge"
        subprocess.run(panel.FLAGS+["-DDUET_UNITS=4",Path(__file__).with_suffix(".cpp"),
                                    "-o",exe],check=True)
        def one(case):
            i,identity=case
            params=" ".join(map(str, (*identity,*curves)))
            output=subprocess.check_output([exe]+(["extended"] if extended else []),input=params+"\n",text=True)
            return validate(identity,list(csv.reader(output.splitlines())),curves,reference,i,extended)
        with ThreadPoolExecutor(jobs) as pool, path.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one,enumerate(origins)):
                writer.writerows(batch)
                f.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    origins=[c[:4] for c in order.cases() if c[6]==3][:16]
    run(args.output,args.jobs,origins,range(9),order.load(args.reference))
