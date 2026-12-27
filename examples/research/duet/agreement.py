"""Development test of a rule with no single-sign prediction at full risk."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
import subprocess
import tempfile
if __package__:
    from . import panel
else:
    import panel

HEADER = panel.HEADER[:4]+["offsets","mu","arm"]+panel.HEADER[9:27]+[f"mask{k}" for k in range(16)]+["majority"]
ORDER = "warm second third hard probe cut_probe intact noise_a noise_b cut a1 a3 b0 b2 only_gg".split()


def cases():
    for i,offsets,mu,arm in product(range(4),[0,4],[2,8],range(3)):
        yield 960000017+2111*i,970000001+2161*i,1-2*(i%2),1-2*(i//2),offsets,mu,arm


def validate(key,rows):
    if len(rows)!=len(ORDER):
        raise ValueError("incomplete case")
    for row,k in zip(rows,ORDER):
        if len(row)!=len(HEADER) or row[:8]!=list(map(str,(*key,k))):
            raise ValueError("unexpected identity")
        x=dict(zip(HEADER[8:],map(int,row[8:])))
        if min(x.values())<0 or x["alive"]>512 or x["breeders"]>x["births"] or (
            x["decisions"]!=sum(x[j] for j in ("gg","gb","bg","bb")) or
            any(x["g"+j]>x[j] for j in ("gg","gb","bg","bb"))):
            raise ValueError("invalid totals")
        if k not in ORDER[:4] and x["mutations"]:
            raise ValueError("recipient mutation")
        if k.endswith("probe"):
            if x["alive"]!=256 or any(map(int,row[9:25])) or sum(map(int,row[25:41]))!=panel.DEN or (
                x["majority"]>256 or not 57*x["majority"]<=x["mask9"]<=56*(256+x["majority"])):
                raise ValueError("invalid action probe")
            if k=="cut_probe" and any(x[f"mask{j}"] for j in range(16) if j not in (0,5,10,15)):
                raise ValueError("response to an earlier sign after feedback cut")
        elif any(map(int,row[25:])):
            raise ValueError("unexpected probe")
    return rows


def run(path, jobs, designs):
    with tempfile.TemporaryDirectory() as tmp:
        exe={}
        for offsets in [0,4]:
            exe[offsets]=Path(tmp)/str(offsets)
            flags=["-DDUET_EVOLVE_INTERCEPT"] if offsets else []
            subprocess.run(panel.FLAGS+flags+["-DDUET_UNITS=4", Path(__file__).with_suffix(".cpp"),
                                              "-o",exe[offsets]],check=True)
        def one(key):
            params=" ".join(map(str,(*key[:4],*key[5:])))
            output=subprocess.check_output([exe[key[4]]],input=params+"\n",text=True)
            return validate(key,list(csv.reader(output.splitlines())))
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
