"""Development test of matched exposure sums for lag two plus lag three."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
import tempfile
import subprocess
if __package__:
    from . import panel
else:
    import panel

HEADER = panel.HEADER[:5]+["mu","profile","extended"]+panel.HEADER[9:]
STAGES = "warm first add middle rise hard probe intact noise_a noise_b".split()
EXTRA = "cut a1 a3 b2 b4 swap_lags".split()


def cases():
    for i, d, (n, mu) in product(range(4),range(5),[(3,4),(4,2),(4,4),(4,6)]):
        yield (825000007+2017*i,835000021+2141*i,1-2*(i%2),1-2*((i//2)%2),n,mu,d,0)


def validate(case,rows):
    order = STAGES+(EXTRA if case[-1] else [])
    if len(rows) != len(order):
        raise ValueError("incomplete case")
    for row, name in zip(rows, order):
        if len(row) != len(HEADER) or row[:9] != list(map(str, (*case,name))):
            raise ValueError("wrong identity")
        x = dict(zip(HEADER[9:],map(int,row[9:])))
        if min(map(int,row[9:33])) < 0 or x["alive"] > 512 or x["breeders"] > x["births"]:
            raise ValueError("invalid counts")
        if (sum(x[k] for k in ("gg","gb","bg","bb"))!=x["decisions"] or
                x["good"]+x["bad"]>sum(x["g"+k] for k in ("gg","gb","bg","bb")) or
                any(x["g"+k]>x[k] for k in ("gg","gb","bg","bb")) or
                2*x["births"]>x["decisions"] or not x["good"]<=x["earned"]<=7*x["good"]
                or not x["bad"]<=x["lost"]<=7*x["bad"]):
            raise ValueError("decision accounting")
        if name not in STAGES[:6] and x["mutations"]:
            raise ValueError("recipient mutation")
        if name=="probe":
            if (x["alive"]!=256 or any(map(int,row[10:26])) or x["ctx"]!=panel.DEN or
                    any(abs(int(v))>panel.DEN for v in row[27:]) or x["majority"]>256 or
                    x["a2"]!=x["hit0"]-x["hit2"] or x["b3"]!=x["hit0"]-x["hit1"] or
                    x["joint"]>min(x["hit0"],*(panel.DEN-x["hit"+j] for j in "123")) or
                    not 57*x["majority"]<=x["joint"]<=56*(256+x["majority"])):
                raise ValueError("invalid probe")
        elif any(map(int,row[26:])):
            raise ValueError("unexpected probe")
    return rows


def run(path, jobs, inputs):
    inputs = list(inputs)
    with tempfile.TemporaryDirectory() as tmp:
        def binary(n):
            return Path(tmp) / ("depth"+str(n))
        def compile_one(n):
            subprocess.run(panel.FLAGS+[f"-DDUET_UNITS={n}", Path(__file__).with_suffix(".cpp"),
                                        "-o", binary(n)], check=True)
        def one(case):
            params = " ".join(map(str, (*case[:4], *case[5:])))
            output = subprocess.check_output([binary(case[4])],input=params+"\n",text=True)
            return validate(case,list(csv.reader(output.splitlines())))
        with ThreadPoolExecutor(jobs) as pool, path.open("x",newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            list(pool.map(compile_one,sorted({c[4] for c in inputs})))
            for rows in pool.map(one,inputs):
                writer.writerows(rows)
                f.flush()


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    args = p.parse_args()
    run(args.output,args.jobs,cases())
