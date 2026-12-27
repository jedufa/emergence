"""Explore delayed agreement beyond the first period of full exposure."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from itertools import product
from pathlib import Path
import tempfile
import subprocess
if __package__:
    from . import activation, panel
else:
    import activation, panel

HEADER = activation.HEADER[:6]+["cost"]+activation.HEADER[7:]
ORDER = [(-1,k) for k in ("warm","second","third","hard","probe")] + [
    (cost,k) for cost in [0,2,3] for k in "extend1 extend2 extend3 probe intact noise_a noise_b cut".split()]


def cases(extend=False):
    for i,act,mu in product(range(4),[8,9,10,11,12] if extend else [1,3,5,6,7],[8,2]):
        yield 960000017+2111*i,970000001+2161*i,1-2*(i%2),1-2*(i//2),act,mu


def validate(key,rows):
    if len(rows)!=len(ORDER):
        raise ValueError("incomplete case")
    for row,(cost,label) in zip(rows,ORDER):
        if len(row)!=len(HEADER) or row[:8]!=list(map(str,(*key,cost,label))):
            raise ValueError("unexpected identity")
        x=dict(zip(HEADER[8:],map(int,row[8:])))
        if min(x.values())<0 or x["alive"]>512 or x["breeders"]>x["births"] or (
            x["decisions"]!=sum(x[j] for j in ("gg","gb","bg","bb")) or
            any(x["g"+j]>x[j] for j in ("gg","gb","bg","bb"))):
            raise ValueError("invalid totals")
        if label=="probe":
            if x["alive"]!=256 or any(map(int,row[9:25])) or sum(map(int,row[25:41]))!=panel.DEN or (
                x["majority"]>256 or not 57*x["majority"]<=x["mask9"]<=56*(256+x["majority"])):
                raise ValueError("invalid probe")
        elif any(map(int,row[25:])):
            raise ValueError("unexpected probe")
        if label in ("intact","cut","noise_a","noise_b") and x["mutations"]:
            raise ValueError("recipient mutation")
    return rows


def run(output,jobs,keys):
    keys=list(keys)
    with tempfile.TemporaryDirectory() as tmp:
        exe={}
        for act in sorted(set(k[4] for k in keys)):
            assert 1<=act<=12
            exe[act]=Path(tmp)/str(act)
            subprocess.run(panel.FLAGS+[f"-DDUET_ACTIVATION={act-1}","-DDUET_UNITS=4",
                            Path(__file__).with_suffix(".cpp"),"-o",exe[act]],check=True)
        def one(key):
            text=subprocess.check_output([exe[key[4]]],input=" ".join(map(str,(*key[:4],key[5])))+"\n",text=True)
            return validate(key,list(csv.reader(text.splitlines())))
        with ThreadPoolExecutor(jobs) as pool, output.open("x",newline="") as f:
            writer=csv.writer(f,lineterminator="\n")
            writer.writerow(HEADER)
            for batch in pool.map(one,keys):
                writer.writerows(batch)
                f.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--extend",action="store_true")
    args=p.parse_args()
    run(args.output,args.jobs,cases(args.extend))
