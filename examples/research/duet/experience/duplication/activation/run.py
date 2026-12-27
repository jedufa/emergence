"""Replay blank controls and collect the first decision affected by spare writes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication import run as r
from examples.research.duet.experience.upkeep.run import require

KEYS = [(s,m) for s in r.SEEDS for m in (1,2)]
DECISION = ('seed mode step slot uid age real blank history scores alt_scores ticks living '
            'eligible populated first_mark first_open').split()
ROWS = ('seed mode side unit writer written template hops own partner restore add '
        'original current control motor0 motor1').split()


def one(exe,key):
    s,m = key
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run([exe,Path(work)/'prefix'],input=f'{s} {m}\n',text=True,
                                capture_output=True)
    require(not result.returncode,f'{s} {m} {result.returncode} {result.stderr[-300:]}')
    first,*rows,last = csv.reader(result.stdout.splitlines())
    event = [str(s),str(m)]+first+last
    details = [event[:2]+row for row in rows]
    require(len(event)==len(DECISION) and all(len(row)==len(ROWS) for row in details),'schema')
    require(bool(rows)==bool(int(first[0])),'tracing')
    return event,details


def build(root,alt=False):
    return r.opening.build(root,'alt' if alt else 'main',source=HERE/'trace.cpp')


def run(exe,out,keys,jobs):
    start = time.monotonic()
    out.mkdir()
    with (out/'events.csv').open('x') as events,(out/'rows.csv').open('x') as rows, \
            ThreadPoolExecutor(jobs) as pool:
        a = csv.writer(events,lineterminator='\n')
        b = csv.writer(rows,lineterminator='\n')
        a.writerow(DECISION)
        b.writerow(ROWS)
        for i,(event,details) in enumerate(pool.map(lambda key:one(exe,key),keys),1):
            b.writerows(details)
            rows.flush()
            a.writerow(event)
            events.flush()
            if i%16==0 or i==len(keys):
                print(f'{i}/{len(keys)} in {time.monotonic()-start:.1f}s',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--exe',type=Path)
    cli.add_argument('--jobs',type=int,default=1)
    cli.add_argument('--start',type=int,default=0)
    cli.add_argument('--stop',type=int,default=len(KEYS))
    args = cli.parse_args()
    require(0<=args.start<args.stop<=len(KEYS) and args.jobs>0,'range')
    with tempfile.TemporaryDirectory() as work:
        run(args.exe.resolve() if args.exe else build(Path(work)),args.out,
            KEYS[args.start:args.stop],args.jobs)
