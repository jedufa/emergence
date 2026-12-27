"""Compare availability, retention and behavior over all scheduled mild censuses."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.headroom.from_birth import run, analyze
from examples.research.duet.experience.upkeep.analyze import ratio, write


def timeline(data, seeds, arm):
    seen = set()
    for part in range(1,25):
        rows = {s:data[s]["source",part] for s in seeds}
        current = {s for s,r in rows.items() if r["deep"]}
        seen.update(current)
        responses = [ratio(r["favors"]-r["avoids"],r["probes"]) for r in rows.values()]
        yield dict(arm=arm,tick=2400*part,origins=len(rows),
                   living=sum(r["active"]>0 for r in rows.values()),
                   now=len(current),ever=len(seen),lost=len(seen-current),
                   half=sum(0<r["active"]<=2*r["deep"] for r in rows.values()),
                   width=mean(ratio(r["power"],r["active"]) for r in rows.values()),
                   wide=mean(ratio(r["wide"],r["active"]) for r in rows.values()),
                   depth=mean(ratio(r["deep"],r["active"]) for r in rows.values()),
                   silent=mean(ratio(r["silent_power"],2*r["active"]) for r in rows.values()),
                   response=mean(responses),positive=sum(x>0 for x in responses),
                   negative=sum(x<0 for x in responses),
                   births=sum(r["births"] for r in rows.values()),
                   debits=sum(r["actual"] for r in rows.values()))


def generate(lag, raw):
    for arm in run.ARMS:
        data = {}
        for s in run.SEEDS:
            with (raw/f"{s}_{arm}.csv").open(newline="") as src:
                rows = csv.reader(src)
                run.require(next(rows,None)==run.HEADER,"raw header")
                data[s] = analyze.validate(lag,(s,arm),list(rows))
        yield from timeline(data,run.SEEDS,arm)


def analyze_trajectory(lag, directory, raw, check):
    analyze.analyze(lag,directory,raw,check=True)
    table = directory/"trajectory.csv"
    with tempfile.TemporaryDirectory() as work:
        result = Path(work)/"timeline.csv" if check else table
        write(result,generate(lag,raw))
        run.require(result.read_bytes()==table.read_bytes(),"different timeline")
    print("Verified",lag,"trajectory",sha256(table.read_bytes()).hexdigest())


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--lag",type=int,choices=[5,7],default=7)
    cli.add_argument("--raw",type=Path,required=True)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    analyze_trajectory(args.lag,args.directory,args.raw,args.check)
