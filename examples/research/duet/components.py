"""Replay and decompose transfers using the same sequential donors."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from pathlib import Path
import tempfile
import subprocess
import numpy as np
if __package__:
    from . import panel
else:
    import panel

ORDER = ("hard intact circuit with_policy with_traits policy_uptake except_uptake bias energy "
         "bias_energy other no_bias no_energy").split() + [
    name+str(level) for level in (-48,-32,-16,0,8,16,24,40) for name in ("level_","uptake_")]
HEADER = panel.HEADER[:4]+panel.HEADER[9:27]


def check(rows, i, data, development):
    if len(rows) != len(ORDER):
        raise ValueError("incomplete components")
    for r, k in zip(rows,ORDER):
        if len(r) != len(HEADER) or r[:5] != list(map(str, (*panel.seeds(i,development), k))):
            raise ValueError("invalid components key")
        x = dict(zip(HEADER[5:], map(int,r[5:])))
        if min(x.values()) < 0 or x["alive"] > 512 or x["breeders"] > x["births"]:
            raise ValueError("invalid counts")
        if k != "hard" and x["mutations"]:
            raise ValueError("new circuit mutation")
        if k in ORDER[:5] and any(x[u] != data[k][u][i] for u in x):
            raise ValueError("replay mismatch")
    return rows


def run(source, path, jobs, development):
    data = panel.load(source,development)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"parts"
        subprocess.run(panel.FLAGS+[Path(__file__).with_suffix(".cpp"),"-o",exe],check=True)
        def one(i):
            parameters = " ".join(map(str,panel.seeds(i,development)))+"\n"
            output = subprocess.check_output([exe],input=parameters,text=True)
            return check(list(csv.reader(output.splitlines())),i,data,development)
        with ThreadPoolExecutor(jobs) as pool, path.open("x",newline="") as f:
            w = csv.writer(f,lineterminator="\n")
            w.writerow(HEADER)
            for batch in pool.map(one, range(panel.DEVELOPMENT if development else panel.N)):
                w.writerows(batch)
                f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=4)
    p.add_argument("--development",action="store_true")
    args = p.parse_args()
    run(args.source,args.output,args.jobs,args.development)
