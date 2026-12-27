"""Check forward roots using an independent, backwards traversal."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.origin import trace

ORDER=[(s,m) for s in trace.STAGES for m in trace.MOTIFS]
FIELDS=("seed host stage motif alive carriers children relatives related_carriers "
        "strands carrier_strands first_tick first_uid any_tick any_uid "
        "continuous_tick continuous_uid unchanged_tick unchanged_uid").split()


def validate(record,rows):
    if len(rows)!=len(ORDER):
        raise ValueError("incomplete reverse traversal")
    for row,(s,m) in zip(rows,ORDER):
        x=record[s,m,0]
        if (len(row)!=len(FIELDS) or
                row[:6]!=list(map(str,(x["seed"],x["host"],s,m,x["alive"],x["carriers"])))):
            raise ValueError("wrong endpoint")
        v=dict(zip(FIELDS[4:],map(int,row[4:])))
        expected=[record[s,m,k][key] for k in range(4) for key in ("tick","uid")]
        if (list(map(int,row[11:]))!=expected or v["carrier_strands"]!=x["descendants"]
                or not v["alive"]>=v["relatives"]>=v["strands"]>=v["carrier_strands"]>=0
                or not v["carriers"]>=v["related_carriers"]>=v["carrier_strands"]
                or v["relatives"]<v["related_carriers"] or v["children"]<0):
            raise ValueError("pedigrees disagree")
    return rows


def replay(exe,record):
    x=record["donor","delta",0]
    raw=subprocess.check_output([exe],text=True,input=f"{x['seed']} {x['host']}\n")
    return validate(record,list(csv.reader(raw.splitlines())))


def run(records,path,jobs):
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"backward"
        subprocess.run(trace.FLAGS+[Path(__file__).with_suffix(".cpp"),"-o",exe],check=True)
        with path.open("x",newline="") as f, ThreadPoolExecutor(jobs) as pool:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(FIELDS)
            for batch in pool.map(lambda record: replay(exe,record),records):
                w.writerows(batch)
                f.flush()


def check(records,path):
    with path.open() as f:
        reader=csv.reader(f)
        if next(reader,None)!=FIELDS:
            raise ValueError("wrong reverse header")
        rows=list(reader)
    n=len(ORDER)
    if len(rows)!=n*len(records):
        raise ValueError("incomplete reverse panel")
    for i,record in enumerate(records):
        validate(record,rows[n*i:n*(i+1)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("ancestry",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    records=trace.load(trace.cases(args.panel),args.ancestry)
    if not args.score_only:
        run(records,args.output,args.jobs)
    check(records,args.output)
    print("Reverse tallies verified on",len(records),"paired origins")
