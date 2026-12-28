"""Birth interventions after the verified shared development prefix."""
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


def customize(cu,level,directory,alternate):
    path=directory.parent/'duplication/world.cpp'
    s=path.read_text()
    for before,after in [
        ('}\n\nint main(int argc,char** argv) {',
         '#include "lineage/assembly/intervention.hpp"\n}\n\nint main(int argc,char** argv) {'),
        ('    for (int i=1;i<=24;++i) {',
         '    std::unique_ptr<Arena> saved; std::unique_ptr<Spare> observer;\n    for (int i=1;i<=24;++i) {'),
        ('        if (i>=22)', '''        if (i==15) {
            saved=std::make_unique<Arena>(*z);
            observer=std::make_unique<Spare>(w);
        }
        if (i>=22)'''),
        ('    return std::cout.flush() ? 0 : 1;',
         '    replay_edits(*saved,*observer,env,base);\n    return std::cout.flush() ? 0 : 1;'),
    ]:
        s=w.r.opening.replace(path,s,before,after)
    path.write_text(s)


def simulate(root, mode):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe=w.r.opening.build(Path(work),mode,w.r.HERE/'world.cpp',customize=customize)
        print('Built assembly intervention',mode,flush=True)
        frame=root/'frame'
        with (root/'stdout.txt').open('x') as out,(root/'stderr.txt').open('x') as err:
            result=subprocess.run([exe,frame],input=f'{SEED} {MODE}\n',stdout=out,stderr=err,text=True)
        w.require(result.returncode==0,(root/'stderr.txt').read_text()[-2000:])
    def digest(s):
        return sha256(Path(str(frame)+s).read_bytes()).hexdigest()
    with (root/'stdout.txt').open() as f:
        row,*treatments=csv.reader(f)
    row.extend(digest(s) for s in ('','.entry','.0','.1','.2'))
    ref=w.reference()[(SEED,MODE)]
    w.require(row==list(map(str,ref.values())), 'historical source drift')
    with (root/'frame.interventions.csv').open() as f:
        header,*metadata=csv.reader(f)
    with (HERE.parent/'data/prevention.csv').open() as f:
        old={r['arm']:r for r in csv.DictReader(f)}
    w.require(len(metadata)==len(treatments)==14, 'missing intervention')
    rows=[]
    for r,details in zip(treatments,metadata):
        name=r[0]
        w.require(details[0]==name, 'order mismatch')
        observed=[*details,*r[1:],digest('.'+name+'.entry'),digest('.'+name+'.0')]
        if name in ('restart','copy','sham'):
            control=old['prevent' if name=='copy' else 'factual']
            expected=[control['normal_'+k] for k in w.r.MEASURES]
            expected+=[control['entry_sha256'],control['normal_sha256']]
            w.require(observed[-len(expected):]==expected, 'prior control drift')
        rows.append(observed)
    (root/'interventions.csv').write_bytes(w.a.encode(
        [*header,*w.r.MEASURES,'entry_sha256','end_sha256'],rows))
    print('Verified archived metrics, all five states and three intervention controls',mode,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['main','alt'],default='main')
    a=p.parse_args()
    simulate(a.out,a.mode)
