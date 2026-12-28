"""Fresh-world CPU comparison with an archived physical control and alternate builds."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication import run as old
from examples.research.duet.experience.duplication.lineage.run import customize
from examples.research.duet.experience.upkeep.run import require

ORIGINS = list(map(int,(HERE/'seeds.txt').read_text().splitlines()))
assert ORIGINS==[2936001787+5531*i for i in range(256)]
ARMS = ['copy','random','template','transfer']
BASE = old.HEADER[:25]
EXTRA = ('points favors avoids all_probes all_changes first_block ref_agents refs cap appended '
         'passed conflicts moved limited nested shared neutral_checks samples score_delta action_delta first_delta').split()
NAMES = ['normal','third','withdraw']
HEADER = ['seed','arm',*BASE[2:],*EXTRA]+[a+'_'+k for a in NAMES for k in old.MEASURES]+[
    k+'_sha256' for k in ('prefix','entry',*NAMES)]+[k+'_refs_sha256' for k in ('entry',*NAMES)]
CONTROL_KEYS = [(3957669562,0),(3953802300,1)]
KEYS = [(s,i) for s in ORIGINS for i in range(4)]


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open('x',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=HEADER,lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def one(exe,seed,arm,control=False,keep=None):
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'frame' if keep is None else keep
        result=subprocess.run([exe,path],input=f'{seed} {arm} {int(control)}\n',
                              capture_output=True,text=True)
        require(not result.returncode,f'{seed} {arm} exit {result.returncode} {result.stderr[-1100:]}')
        row,=csv.reader(result.stdout.splitlines())
        require(row[:2]==[str(seed),str(arm)] and len(row)==len(HEADER)-9,
                f'driver schema: {len(row)}, expected {len(HEADER)-9}')
        row[1]=ARMS[arm]
        for suffix in ('','.entry','.0','.1','.2','.entry.ref','.0.ref','.1.ref','.2.ref'):
            f=Path(str(path)+suffix)
            if suffix in ('.2','.2.ref') and arm!=3 and (not control or suffix=='.2.ref'):
                require(not f.exists(),'unexpected endpoint')
                row.append('')
                continue
            data=f.read_bytes()
            if not suffix.endswith('.ref'):
                require(len(data)>=265472,'incomplete frame')
            else:
                index={'.entry.ref':'active','.0.ref':'normal_active','.1.ref':'third_active','.2.ref':'withdraw_active'}
                require(len(data)==20*int(row[HEADER.index(index[suffix])]),'incomplete reference table')
            row.append(sha256(data).hexdigest())
        return dict(zip(HEADER,row,strict=True))


def compare_control(row):
    arm=ARMS.index(row['arm'])
    ref=next(r for r in read(HERE.parent/'data/panel.csv')
             if r['seed']==row['seed'] and r['mode']==str(arm+1))
    for k,value in ref.items():
        if k!='mode':
            field=k.replace('remove_','withdraw_')
            require(row[field]==value,f'archived {k} drift {row[field]} vs {value}')


def build(root,mode):
    return old.opening.build(root,mode,HERE/'experiment.cpp',customize=customize)


def alternate_keys(rows):
    by_key={(int(r['seed']),ARMS.index(r['arm'])):r for r in rows}
    keys=set((ORIGINS[i],a) for i in (0,127,255) for a in range(4))
    for a in range(4):
        keys.update([(s,a) for s in ORIGINS if int(by_key[s,a]['active'])][:2])
    return [k for k in KEYS if k in keys]


def run(root,mode,jobs,reference=None):
    root.mkdir(exist_ok=True)
    source=sha256(b''.join(p.read_bytes() for p in (HERE/'experiment.cpp',HERE/'expression.hpp',
                                                    HERE/'seeds.txt',HERE/'PROTOCOL.md'))).hexdigest()
    stamp=root/'identity.txt'
    if stamp.exists():
        require(stamp.read_text()==source+'\n','changed source or assignment')
    else:
        stamp.write_text(source+'\n')
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(jobs) as pool:
        exe=build(Path(tmp),mode)
        print('Built CPU comparison',mode,flush=True)
        ctl=root/f'control-{mode}.csv'
        if not ctl.exists():
            data=list(pool.map(lambda k:one(exe,*k,control=True),CONTROL_KEYS))
            for r in data:
                compare_control(r)
            write(ctl,data)
        for r in read(ctl):
            compare_control(r)
        print('Verified both old measured histories and all ten digests.',flush=True)
        if reference=='controls':
            return
        alt=mode=='alt'
        ref=read(root/'panel.csv') if alt else None
        tasks=alternate_keys(ref) if alt else KEYS
        if alt:
            lookup={(int(r['seed']),ARMS.index(r['arm'])):r for r in ref}
        folder=root/('reruns' if alt else 'results')
        folder.mkdir(exist_ok=True)
        def output(key):
            return folder/f'{key[0]}-{key[1]}.json'
        def execute(key):
            path=output(key)
            if path.exists():
                r=json.loads(path.read_text())
                require(list(r)==HEADER and r['seed']==str(key[0]) and r['arm']==ARMS[key[1]],'invalid cache')
            else:
                r=one(exe,*key)
                temp=path.with_suffix('.tmp')
                temp.write_text(json.dumps(r)+'\n')
                temp.replace(path)
            if alt:
                require(r==lookup[key],f'build drift {key}')
            return r
        start=time.monotonic()
        fs={pool.submit(execute,k):k for k in tasks}
        complete={}
        for i,future in enumerate(as_completed(fs),1):
            complete[fs[future]]=future.result()
            if i%16==0 or i==len(tasks):
                print(f'{mode} {i}/{len(tasks)} in {time.monotonic()-start:.1f} s',flush=True)
        out=root/('alternate.csv' if alt else 'panel.csv')
        records=[complete[k] for k in tasks]
        if out.exists():
            require(read(out)==records,'output drift')
        else:
            write(out,records)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=4,choices=range(1,10))
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--controls',action='store_true')
    a=p.parse_args()
    run(a.out,a.mode,a.jobs,'controls' if a.controls else None)
