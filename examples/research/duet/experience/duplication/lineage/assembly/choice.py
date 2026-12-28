"""Play one selected different action in the otherwise unchanged scenario."""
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
from examples.research.duet.experience.duplication.lineage.assembly import intervene as iv
w=iv.w


def customize(cu,level,directory,alternate):
    iv.customize(cu,level,directory,alternate)
    path=directory.parent/'duplication/world.cpp'
    s=path.read_text()
    for before,after in [
        ('#include "lineage/assembly/intervention.hpp"',
         '#include "lineage/assembly/intervention.hpp"\n#include "lineage/assembly/choice.hpp"'),
        ('    replay_edits(*saved,*observer,env,base);','    replay_choices(*saved,*observer,env,base);'),
    ]:
        s=w.r.opening.replace(path,s,before,after)
    path.write_text(s)


def simulate(root, mode, stage_b):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe=w.r.opening.build(Path(work),mode,w.r.HERE/'world.cpp',customize=customize)
        print('Built choice perturbation',mode,flush=True)
        frame=root/'frame'
        with (root/'stdout.txt').open('x') as out,(root/'stderr.txt').open('x') as err:
            result=subprocess.run([exe,frame],input=f'{iv.SEED} {iv.MODE}\n',stdout=out,stderr=err,text=True)
        w.require(result.returncode==0,(root/'stderr.txt').read_text()[-2000:])
    def digest(s):
        return sha256(Path(str(frame)+s).read_bytes()).hexdigest()
    with (root/'stdout.txt').open() as f:
        row,*treatments=csv.reader(f)
    row.extend(digest(s) for s in ('','.entry','.0','.1','.2'))
    ref=w.reference()[(iv.SEED,iv.MODE)]
    w.require(row==list(map(str,ref.values())), 'historical source drift')
    with (root/'frame.choice.csv').open() as f:
        header,*metadata=csv.reader(f)
    with (HERE.parent/'data/receipts.csv').open() as f:
        native=next(r for r in csv.DictReader(f) if r['study']=='witness'
                    and r['relative_artifact']=='factual/frame.witness.native')
    w.require(digest('.native')==native['sha256'], 'prior native state mismatch')
    with stage_b.open() as f:
        old={r['arm']:r for r in csv.DictReader(f)}
    w.require(len(metadata)==len(treatments)==6+min(4,int(metadata[0][11])), 'missing arm')
    rows=[]
    for r,details in zip(treatments,metadata):
        name=r[0]
        w.require(details[0]==name, 'order mismatch')
        observed=[*details,*r[1:],digest('.'+name+'.entry'),digest('.'+name+'.0')]
        if name in ('restart','copy','first_choice_rest'):
            expected=[old[name][k] for k in (*w.r.MEASURES,'entry_sha256','end_sha256')]
            w.require(observed[-len(expected):]==expected, 'prior control drift')
        rows.append(observed)
    (root/'choices.csv').write_bytes(w.a.encode(
        [*header,*w.r.MEASURES,'entry_sha256','end_sha256'],rows))
    print('Verified archived state, original native bytes at decision, and all unaltered arms',mode,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['main','alt'],default='main')
    p.add_argument('--stage-b',type=Path,default=HERE/'data/interventions.csv')
    a=p.parse_args()
    simulate(a.out,a.mode,a.stage_b)
