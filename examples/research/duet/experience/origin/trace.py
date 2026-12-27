"""Reconstruct pedigree strands in the archived two-unit acquisition panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.memory import acquire

FLAGS = acquire.explore.FLAGS + ["-DDUET_UNITS=2"]
ROUTES = "required_new required_parent assembled sufficient inherited maintained".split()
STAGES = ("donor", "founders", "host")
MOTIFS = ("delta", "motor")
FIELDS = ("seed host stage motif root alive carriers descendants continuous unchanged "
          + " ".join(ROUTES) + " tick uid route changes receiver varied "
          "a select_a a0 a1 b select_b b0 b1 copy0 copy1").split()
ORDER = [(stage, motif, str(k)) for stage in STAGES for motif in MOTIFS for k in range(4)]
TEXT = {"stage", "motif", "route", "a0", "a1", "b0", "b1", "copy0", "copy1"}


def genome(a, b):
    if any(len(x) != 22 or set(x) - set("0123456") for x in (a, b)):
        raise ValueError("invalid chromosome")
    return [int(i)+int(j)-6 for i, j in zip(a, b)]


def motif(g):
    def sign(v):
        return int(v>0)-int(v<0)
    if g[2] == g[3]:
        return -1, 0
    i = int(g[3] > g[2])
    if not g[i] or sign(g[i]) != -sign(g[5+i])*sign(g[1-i]):
        return -1, 0
    return i, int(len(set(g[8+i::2]))>1)


def check_event(x):
    if x["route"] == "absent":
        if (any(x[k] for k in ("tick","uid","changes","a","b","select_a","select_b","varied"))
                or x["receiver"] != -1 or any(x[k] != "3"*22 for k in TEXT-{"route","stage","motif"})):
            raise ValueError("nonempty missing event")
        return
    if (not 1 <= x["tick"] <= (21600 if x["stage"]=="host" else 14400)
            or min(x["a"], x["b"], x["uid"]) < 1 or x["a"] == x["b"]
            or x["select_a"] not in (0,1) or x["select_b"] not in (0,1)):
        raise ValueError("invalid birth")
    def expresses(g):
        receiver, varied = motif(g)
        return receiver >= 0 and (x["motif"] == "delta" or varied)
    pa, pb = genome(x["a0"],x["a1"]), genome(x["b0"],x["b1"])
    a, b = x["a"+str(x["select_a"])], x["b"+str(x["select_b"])]
    child = genome(x["copy0"], x["copy1"])
    substitutions = [abs(int(i)-int(j)) for i,j in zip(a+b, x["copy0"]+x["copy1"])]
    if (not expresses(child) or motif(child)!=(x["receiver"],x["varied"])
            or max(substitutions)>1 or sum(substitutions)!=x["changes"]
            or (x["tick"]>14400 and x["changes"])):
        raise ValueError("invalid child or substitutions")
    parent = expresses(pa) or expresses(pb)
    possible = expresses(genome(a,b))
    index = (4 if parent else 2) + bool(x["changes"]) if possible else int(parent)
    if x["route"] != ROUTES[index]:
        raise ValueError("inconsistent assembly route")


def validate(key, rows, observed):
    if len(rows) != len(ORDER):
        raise ValueError("incomplete pedigree")
    out = {}
    for idx, (row, expected) in enumerate(zip(rows, ORDER)):
        if len(row) != len(FIELDS) or row[:5] != [*map(str,key[:2]), *expected]:
            raise ValueError("unexpected pedigree identity")
        x = {k: (v if k in TEXT else int(v)) for k,v in zip(FIELDS,row)}
        check_event(x)
        stage, m, root = expected
        archived = observed["own" if stage=="host" else "6"]
        kind = "opposing" if m=="delta" else "motor"
        if stage != "founders" and (int(archived["alive"]), int(archived[kind])) != (x["alive"],x["carriers"]):
            raise ValueError("wrong endpoint census")
        if stage == "founders" and x["alive"] != (256 if int(archived["alive"]) else 0):
            raise ValueError("wrong transplant")
        if (not x["alive"] >= x["carriers"] >= x["descendants"] >= x["continuous"] >= x["unchanged"] >= 0
                or min(x[k] for k in ROUTES)<0 or
                (x["route"]!="absent" and not x[x["route"]])):
            raise ValueError("invalid ancestry counts")
        if (x["route"]=="absent") != (not (sum(x[k] for k in ROUTES) if root=="0" else x["carriers"])):
            raise ValueError("inconsistent event presence")
        if root!="0":
            if row[5:16]!=rows[idx-1][5:16]:
                raise ValueError("inconsistent root counts")
            first=out[stage,m,0]
            prev=out[stage,m,int(root)-1]
            if x["carriers"]:
                if (x["tick"],x["uid"]) < (prev["tick"],prev["uid"]):
                    raise ValueError("invalid root order")
                desc=("descendants","continuous","unchanged")[int(root)-1]
                if (x["tick"]==first["tick"] and x["uid"]==first["uid"]) != bool(x[desc]):
                    raise ValueError("invalid first carrier transmission")
        out[stage,m,int(root)] = x
    for m in MOTIFS:
        donor, founders, host = [out[s,m,0] for s in STAGES]
        if (any(donor[k]!=founders[k] for k in ROUTES) or
                any(donor[k]>host[k] for k in ROUTES) or
                (donor["tick"],donor["uid"])!=(founders["tick"],founders["uid"])):
            raise ValueError("invalid accumulation")
    return out


def replay(exe, key, checks):
    raw = subprocess.check_output([exe], input=f"{key[0]} {key[1]}\n", text=True)
    parsed = list(csv.reader(raw.splitlines()))
    if [r[1:] for r in parsed if r[0]=="check"] != checks:
        raise ValueError(f"archived replay mismatch for {key}")
    if any(r[0] not in ("check","event") for r in parsed):
        raise ValueError("unexpected output")
    rows = [r[1:] for r in parsed if r[0]=="event"]
    validate(key, rows, by_stage(checks))
    return rows


def by_stage(checks):
    return {r[3]:dict(zip(acquire.HEADER,r)) for r in checks}


def cases(panel):
    acquire.load(panel)
    with panel.open() as f:
        rows=[r for r in csv.reader(f) if r[3] in {"initial",*acquire.TRAIN,"own_start","own"}]
    return [(acquire.seeds(i), rows[9*i:9*i+9]) for i in range(acquire.N)]


def run(source, output, jobs):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"trace"
        subprocess.run(FLAGS+[Path(__file__).with_suffix(".cpp"),"-o",exe],check=True)
        with output.open("x",newline="") as f, ThreadPoolExecutor(jobs) as pool:
            w = csv.writer(f,lineterminator="\n")
            w.writerow(FIELDS)
            for batch in pool.map(lambda task: replay(exe,*task),source):
                w.writerows(batch)
                f.flush()


def load(source, path):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=FIELDS:
            raise ValueError("wrong header")
        rows=list(reader)
    n=len(ORDER)
    if len(rows)!=len(source)*n:
        raise ValueError("incomplete origins")
    return [validate(key,rows[i*n:(i+1)*n],by_stage(checks))
            for i,(key,checks) in enumerate(source)]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    source=cases(args.panel)
    if not args.score_only:
        run(source,args.output,args.jobs)
    records=load(source,args.output)
    print("Validated",len(records),"paired origins")
