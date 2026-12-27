"""Independent test of retention when one signal temporarily loses its value."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import subprocess
import sys
import numpy as np
if __package__:
    from . import panel
else:
    import panel

N = 80
MODES = "both only_b only_a neither no_mutation uniform front pulses".split()
STEPS = "t512 t3072 t6144 probe transfer return".split()
ORDER = [("shared",k) for k in ("before","probe","transfer")] + [
    (m,k) for m in MODES for k in STEPS]
HEADER = panel.HEADER[:4]+["path"]+panel.HEADER[9:]


def seeds(i):
    return 860000029+2053*i, 870000019+2111*i, 1-2*(i%2), 1-2*((i//2)%2)


def validate(i, rows, order=ORDER, identity=seeds):
    if len(rows) != len(order):
        raise ValueError("incomplete retention origin")
    previous = {}
    for row, (arm,k) in zip(rows,order):
        if len(row) != len(HEADER) or row[:6] != list(map(str, (*identity(i),arm,k))):
            raise ValueError("wrong identity or order")
        r = dict(zip(HEADER[6:],map(int,row[6:])))
        if min(map(int,row[6:30])) < 0 or r["breeders"] > r["births"] or r["alive"] > 512:
            raise ValueError("invalid counts")
        if (k in ("probe","transfer") or (arm in ("no_mutation","no_network") and k.startswith("t"))) and r["mutations"]:
            raise ValueError("unexpected network change")
        if (sum(r[key] for key in ("gg","gb","bg","bb")) != r["decisions"]
                or r["good"] + r["bad"] > sum(r[key] for key in ("ggg","ggb","gbg","gbb"))
                or any(r["g"+key] > r[key] for key in ("gg","gb","bg","bb"))
                or 2*r["births"] > r["decisions"] or not r["good"] <= r["earned"] <= 7*r["good"]
                or not r["bad"] <= r["lost"] <= 7*r["bad"]):
            raise ValueError("inconsistent decision totals")
        if k=="probe":
            if (r["alive"]!=256 or any(map(int,row[7:23])) or r["ctx"]!=panel.DEN or
                    any(abs(int(v))>panel.DEN for v in row[24:]) or r["majority"]>256 or
                    r["a2"]!=r["hit0"]-r["hit2"] or r["b1"]!=r["hit0"]-r["hit1"] or
                    r["joint"]>min(r["hit0"],*(panel.DEN-r["hit"+j] for j in "123")) or
                    not 57*r["majority"] <= r["joint"] <= 56*(256+r["majority"])):
                raise ValueError("invalid probe")
        elif any(map(int,row[23:])):
            raise ValueError("unexpected probe")
        if k.startswith("t") and k!="transfer":
            if arm in previous and any(r[q]<previous[arm][q] for q in HEADER[7:23]):
                raise ValueError("cumulative total decreased")
            if not previous.get(arm,initial)["alive"]:
                if r["alive"] or (arm in previous and r!=previous[arm]) or (arm not in previous and r["decisions"]):
                    raise ValueError("resumed after extinction")
            previous[arm] = r
        elif k=="before":
            initial = r
        elif k=="return" and not previous[arm]["alive"] and any(r.values()):
            raise ValueError("resumed after extinction")
    return rows


def run(path, jobs, count=N, order=ORDER, identity=seeds, source=Path(__file__).with_suffix(".cpp")):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"absence"
        subprocess.run(panel.FLAGS+[source,"-o",exe],check=True)
        def one(i):
            data = " ".join(map(str,identity(i)))+"\n"
            output = subprocess.check_output([exe],input=data,text=True)
            return validate(i,list(csv.reader(output.splitlines())),order,identity)
        with path.open("x",newline="") as f, ThreadPoolExecutor(jobs) as pool:
            w = csv.writer(f,lineterminator="\n")
            w.writerow(HEADER)
            for batch in pool.map(one,range(count)):
                w.writerows(batch)
                f.flush()


def load(path, count=N, order=ORDER, identity=seeds):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader)!=HEADER:
            raise ValueError("unexpected header")
        rows = list(reader)
    if len(rows)!=count*len(order):
        raise ValueError("incomplete retention panel")
    for i in range(count):
        validate(i,rows[len(order)*i:len(order)*(i+1)],order,identity)
    return {key: {k:np.array([int(r[j]) for r in rows[i::len(order)]])
                  for j,k in enumerate(HEADER) if j not in (4,5)}
            for i,key in enumerate(order)}


def effects(data):
    def success(arm, stage="transfer"):
        return (data[arm,stage]["alive"]>0).astype(int)
    def score(arm, key):
        return data[arm,"probe"][key]/panel.DEN
    def loss(a,b):
        return success(a)-success(b)
    return dict(
        withdrawal_a=loss("both","only_b"),
        withdrawal_b=loss("both","only_a"),
        both_absent=loss("both","neither"),
        response_a=score("both","a2")-score("only_b","a2"),
        response_b=score("both","b1")-score("only_a","b1"),
        segregating=loss("no_mutation","only_b"),
        uniform=loss("uniform","only_b"),
        pulses=loss("pulses","only_b"),
        distributed=loss("pulses","front"),
        concentrated=loss("pulses","uniform"),
        joint=score("pulses","joint")-score("only_b","joint"),
        return_to_source=success("pulses","return")-success("only_b","return"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--jobs",type=int,default=4)
    args = p.parse_args()
    if not args.score_only:
        run(args.output,args.jobs)
    results = panel.summarize(effects(load(args.output)),seed=86837,draws=20000)
    w = csv.DictWriter(sys.stdout,list(results[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(results)
