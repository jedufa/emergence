"""Exploratory comparison of development among the seeds reaching risk under both laws."""
import argparse
import csv
import io
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.opening.gradual import audit
from examples.research.duet.experience.opening.gradual.fresh import run, verify
from examples.research.duet.experience.upkeep.run import require


def matched(data):
    reader = csv.reader(io.StringIO(data.decode(),newline=""))
    require(next(reader)==run.HEADER,"raw header")
    for seed in run.SEEDS:
        cases = {}
        for name in run.ARMS:
            t = verify.validate(seed,name,verify.restore(reader))
            last = t["source",24]
            development = [t["source",i] for i in range(1,25)]
            cases[name] = dict(seed=seed,name=name,entered=last["active"],deep=last["deep"],
                               width_sum=last["power"],end=t["hard",4]["active"],
                               **{k:sum(v[k] for v in development) for k in ("births","decisions","paid")})
        if all(v["entered"] for v in cases.values()):
            yield from cases.values()
    require(next(reader,None) is None,"trailing observation")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,help="write an exploratory table to a new file")
    args = cli.parse_args()
    records = list(matched(audit.join(HERE/"data",run.HEADER)))
    report = audit.table(records)
    if args.out:
        with args.out.open("xb") as stream:
            stream.write(report)
    else:
        require(report==(HERE/"data/matched.csv").read_bytes(),"different matched development")
    for name in run.ARMS:
        sample = [v for v in records if v["name"]==name]
        print(name,len(sample),"pairs",sum(v["deep"]>0 for v in sample),"with deep agents",
              {k:sum(v[k] for v in sample) for k in ("births","decisions","paid","entered","deep","width_sum")})
