"""Single-writing-event prevention, factual and clear/restore controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.withdrawal import replay as w

SEED,MODE=3957669562,1
SUFFIXES=['','.entry','.0','.1','.2']
ARMS=['factual','prevent','sham']
REC=8+512*8+512


def customize(cu,level,directory,alternate):
    path=directory.parent/'duplication/world.cpp'
    s=path.read_text()
    for before,after in [
        ('#include "spare.hpp"','#include "spare.hpp"\n#include "lineage/prevent.hpp"'),
        ('    Spare w(argv[1]);','    Prevent w(argv[1]);\n    if (!(std::cin>>w.arm) || w.arm<0 || w.arm>2) return 2;'),
        ('    const std::string base=argv[1];','    assert(w.hits==1);\n    const std::string base=argv[1];'),
    ]:
        s=w.r.opening.replace(path,s,before,after)
    path.write_text(s)


def execute(exe,folder,arm):
    folder.mkdir()
    frame=folder/'frame'
    result=subprocess.run([exe,frame],input=f'{SEED} {MODE} {arm}\n',
                          capture_output=True,text=True)
    (folder/'stdout.txt').write_text(result.stdout)
    (folder/'stderr.txt').write_text(result.stderr)
    w.require(result.returncode==0,result.stderr[-2000:])
    row=next(csv.reader(result.stdout.splitlines()))
    row.extend(sha256(Path(str(frame)+s).read_bytes()).hexdigest() for s in SUFFIXES)
    if arm!=1:
        w.require(row==list(map(str,w.reference()[(SEED,MODE)].values())), 'factual/sham drift')
    return row


def first_change(control,prevent):
    with control.open('rb') as a,prevent.open('rb') as b:
        while True:
            x,y=a.read(REC),b.read(REC)
            if not x or not y:
                return None
            assert len(x)==len(y)==REC
            t,=struct.unpack_from('<Q',x); u,=struct.unpack_from('<Q',y)
            assert t==u
            if x!=y:
                assert x[:8+512*8]==y[:8+512*8], 'occupant drift before action difference'
                return [(t+1,j,struct.unpack_from('<Q',x,8+8*j)[0],p,q)
                        for j,(p,q) in enumerate(zip(x[-512:],y[-512:])) if p!=q]


def run(root, mode):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(3) as pool:
        exe=w.r.opening.build(Path(work),mode,w.r.HERE/'world.cpp',customize=customize)
        print('Built prevention',mode,flush=True)
        jobs=[pool.submit(execute,exe,root/name,arm) for arm,name in enumerate(ARMS)]
        rows=[f.result() for f in jobs]
    ref=w.reference()[(SEED,MODE)]
    (root/'outcomes.csv').write_bytes(w.a.encode(['arm',*ref.keys()],
                                                [[name,*row] for name,row in zip(ARMS,rows)]))
    def tape(name):
        return root/name/'frame.actions'
    w.require(sha256(tape('factual').read_bytes()).digest()==sha256(tape('sham').read_bytes()).digest(),
              'factual/sham action tape drift')
    def witness(name, suffix):
        return root/name/('frame.witness.'+suffix)
    w.require(witness('factual','native').read_bytes()==witness('prevent','native').read_bytes()
              ==witness('sham','native').read_bytes(), 'native state drift at first decision')
    w.require(witness('factual','csv').read_bytes()==witness('sham','csv').read_bytes(),
              'sham witness drift')
    changed=first_change(tape('factual'),tape('prevent'))
    w.require(changed==[(43403,21,127625,5,0)], 'first decision drift')
    (root/'first_changes.csv').write_bytes(w.a.encode(
        ['decision_tick','slot','agent','factual','prevent'],changed or []))
    print(mode, 'first differences',changed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['main','alt'],default='main')
    a=p.parse_args()
    run(a.out,a.mode)
