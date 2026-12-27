"""Replay any one intact history from empty strands. No result archive is required."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.headroom import analyze as a, register, run

FIELDS = "index seed arm ticks end_active intact_sha256 trace_sha256".split()
ARMS = run.ARMS + register.ARMS


def digest(header, rows):
    # All fields are fixed names, arm identifiers or decimal counts.
    data = "".join(",".join(r)+"\n" for r in [header,*rows])
    return sha256(data.encode("ascii")).hexdigest()


def receipt(key, rows, trace=None):
    """Fingerprint the 24 source and 4 intact hard windows in schedule order."""
    seed,arm = key
    is_register = arm in register.ARMS
    header = register.HEADER if is_register else run.HEADER
    selected = [r for r in rows if r[2] in ("source","hard")]
    if is_register:
        t,_ = register.validate(key,selected,trace,True)
        choices = digest(register.TRACE,trace)
    else:
        t = run.validate(key,selected,True)
        choices = digest(a.TRACE,trace) if trace is not None else ""
    return dict(index=str(run.SEEDS.index(seed)),seed=str(seed),arm=arm,
                ticks=str(sum(v["ticks"] for v in t.values())),
                end_active=str(t["hard",4]["active"]),
                intact_sha256=digest(header,selected),trace_sha256=choices)


def capture(root, supplied):
    """Regenerate reference hashes from a separately validated result archive."""
    if supplied:
        register.read(root/"register")
        base = root/"register"
        cases,header,schedule = register.CASES,register.HEADER,register.schedule
        with (base/"ages.csv").open(newline="") as src:
            records = csv.reader(src)
            run.require(next(records,None)==register.TRACE,"lag header")
            traces = {key:[next(records) for _ in range(12)] for key in cases}
    else:
        base = root
        cases,header,schedule = run.CASES,run.HEADER,run.schedule
        main = a.read(base/"panel.csv")
        choice = a.selected({k:a.source(t) for k,t in main.items()})
        with (base/"solo"/"choices.csv").open(newline="") as src:
            records = csv.reader(src)
            run.require(next(records,None)==a.TRACE,"choices header")
            traces = {choice:list(records)}
    with (base/"panel.csv").open(newline="") as src:
        reader = csv.reader(src)
        run.require(next(reader,None)==header,"panel header")
        for key in cases:
            rows = [next(reader) for _ in schedule(key[1])]
            yield receipt(key,rows,traces.get(key))
        run.require(next(reader,None) is None,"trailing entries")


def load(supplied):
    panel = "register_replays.csv" if supplied else "replays.csv"
    with (HERE/panel).open(newline="") as src:
        reader = csv.DictReader(src)
        run.require(reader.fieldnames==FIELDS,"receipt columns")
        values = list(reader)
    expected = register.CASES if supplied else run.CASES
    run.require([(int(r["seed"]),r["arm"]) for r in values]==expected,"replay order")
    return values


def verify(root, supplied):
    run.require(load(supplied)==list(capture(root,supplied)),"changed intact histories")


def check(folder, expected):
    key = int(expected["seed"]),expected["arm"]
    supplied = key[1] in register.ARMS
    if supplied:
        register.read(folder,[key],True)
    else:
        t = a.read(folder/"panel.csv",[key],True)[key]
        list(a.choices(folder/"choices.csv",t))
    with (folder/"panel.csv").open(newline="") as src:
        rows = list(csv.reader(src))[1:]
    trace = None
    if expected["trace_sha256"]:
        with (folder/("ages.csv" if supplied else "choices.csv")).open(newline="") as src:
            trace = list(csv.reader(src))[1:]
    actual = receipt(key,rows,trace)
    run.require(actual==expected,"single trajectory differs from archived windows")
    return actual


def replay(arm, index, out):
    supplied = arm in register.ARMS
    options = [r for r in load(supplied) if r["arm"]==arm]
    if index is None:
        index = next((i for i,r in enumerate(options) if int(r["end_active"])),0)
    run.require(0<=index<len(options),"index outside arm's seed range")
    expected = options[index]
    print(f"Starting {arm} index {index}, seed {expected['seed']}, no challenge copies",flush=True)
    if supplied:
        register.panel(out,1,[(int(expected["seed"]),arm)],True)
    else:
        run.solo(out,index,arm,False)
    value = check(out,expected)
    print(f"Matched all 28 intact windows over {value['ticks']} ticks. Final active {value['end_active']}.")
    print("SHA256",value["intact_sha256"])
    if value["trace_sha256"]:
        print("Matched the pre-challenge trace.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm",choices=ARMS,default="move")
    cli.add_argument("--index",type=int)
    cli.add_argument("--out",type=Path,help="new directory for the two replay tables")
    args = cli.parse_args()
    if args.out:
        replay(args.arm,args.index,args.out)
    else:
        with tempfile.TemporaryDirectory() as work:
            replay(args.arm,args.index,Path(work)/"replay")
