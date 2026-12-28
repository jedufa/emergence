"""Replay the archived selected history, recording pairing and circuit activation."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.withdrawal import replay as w

SEED,MODE=3957669562,1
SUFFIXES=['','.entry','.0','.1','.2']


def customize(cu,level,directory,alternate):
    path=directory.parent/'duplication/world.cpp'
    s=path.read_text()
    for before,after in [
        ('#include "spare.hpp"','#include "spare.hpp"\n#include "lineage/assembly/observer.hpp"'),
        ('    Spare w(argv[1]);','    Assembly w(argv[1]);'),
    ]:
        s=w.r.opening.replace(path,s,before,after)
    path.write_text(s)


def simulate(root, mode):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe=w.r.opening.build(Path(work),mode,w.r.HERE/'world.cpp',customize=customize)
        print('Built assembly observer',mode,flush=True)
        frame=root/'frame'
        result=subprocess.run([exe,frame],input=f'{SEED} {MODE}\n',capture_output=True,text=True)
        (root/'stdout.txt').write_text(result.stdout)
        (root/'stderr.txt').write_text(result.stderr)
        w.require(result.returncode==0,result.stderr[-2000:])
        row=next(csv.reader(result.stdout.splitlines()))
        row.extend(sha256(Path(str(frame)+s).read_bytes()).hexdigest() for s in SUFFIXES)
        ref=w.reference()[(SEED,MODE)]
        w.require(row==list(map(str,ref.values())), 'historical source drift')
        print('All historical metrics and five state hashes match',mode,flush=True)
    records=[]
    for path in sorted(root.glob('frame*')):
        records.append([path.name,path.stat().st_size,sha256(path.read_bytes()).hexdigest()])
    (root/'receipt.csv').write_bytes(w.a.encode(['file','bytes','sha256'],records))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['main','alt'],default='main')
    a=p.parse_args()
    simulate(a.out,a.mode)
