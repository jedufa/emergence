"""Evolve a second sensory input from zero under a paired CPU schedule."""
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

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.feedback import driver
from examples.research.duet.experience.duplication.relative import run as source

require=source.require
ORIGINS=source.ORIGINS
ARMS=['energy','effort','amount','intake','shuffle']
CONTROL=[3957669562,3950081279]
KEYS=[(k,i) for k in ORIGINS for i in range(1,5)]
OUTCOMES=['normal','third','silence','recent']
HEADER=('seed arm at2400 at4800 ticks decisions births paid growths points eligible copied checks '
        'active width deep cap sensed sensor_rows replay_checks last suppressed replaced old_energy '
        'nonempty sign_changes singletons eligible_ticks').split()+[
    a+'_'+k for a in OUTCOMES for k in source.old.MEASURES]+[
    k+'_sha256' for k in ('prefix','entry',*OUTCOMES)]+[
    k+'_inputs_sha256' for k in ('entry',*OUTCOMES)]
RECHECK=('at2400 at4800 ticks decisions births paid growths eligible checks active width deep '
         'entry_sha256 prefix_sha256 normal_sha256 third_sha256').split()+[
    a+'_'+k for a in ('normal','third') for k in source.old.MEASURES]


def one(exe,seed,arm,control=False,keep=None):
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'frame' if keep is None else keep
        result=subprocess.run([exe,path],input=f'{seed} {arm} {int(control)}\n',
                              capture_output=True,text=True)
        require(not result.returncode,f'{seed} {arm} exit {result.returncode} {result.stderr[-1100:]}')
        row,=csv.reader(result.stdout.splitlines())
        require(row[:2]==[str(seed),str(arm)] and len(row)==len(HEADER)-11,
                f'driver schema: {len(row)}, expected {len(HEADER)-11}')
        row[1]=ARMS[arm]
        for suffix in ('','.entry','.0','.1','.2','.3','.entry.inputs','.0.inputs','.1.inputs',
                       '.2.inputs','.3.inputs'):
            f=Path(str(path)+suffix)
            if control and suffix in ('.3','.2.inputs','.3.inputs'):
                require(not f.exists(),'unexpected endpoint')
                row.append('')
                continue
            data=f.read_bytes()
            if not suffix.endswith('.inputs'):
                require(len(data)>=265472,'incomplete frame')
            row.append(sha256(data).hexdigest())
        return dict(zip(HEADER,row,strict=True))


def check_archive(r):
    ref=next(x for x in source.read(HERE.parent/'data/panel.csv')
             if x['seed']==r['seed'] and x['mode']=='1')
    for k in RECHECK:
        require(r[k]==ref[k],f'archived {k} drift {r[k]} vs {ref[k]}')
    for k in (*source.old.MEASURES,'sha256'):
        require(r['silence_'+k]==ref['remove_'+k],f'archived mark control drift {k}')


def write(path,rows):
    if path.exists():
        require(source.read(path)==rows,'output drift')
        return
    with path.open('x',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=HEADER,lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def alternate_keys(rows):
    by_key={(int(r['seed']),ARMS.index(r['arm'])):r for r in rows}
    keys=set((ORIGINS[i],a) for i in (0,127,255) for a in range(1,5))
    for a in range(1,5):
        keys.update([(s,a) for s in ORIGINS if int(by_key[s,a]['active'])][:2])
    return [k for k in KEYS if k in keys]


def run(root,mode,jobs,controls,old_path=None):
    root.mkdir(exist_ok=True)
    identity=sha256(b''.join((HERE/f).read_bytes() for f in (
        'experiment.cpp','sensor.hpp','driver.py','PROTOCOL.md','../relative/seeds.txt'))).hexdigest()
    stamp=root/'identity.txt'
    if stamp.exists():
        require(stamp.read_text()==identity+'\n','changed source or assignment')
    else:
        stamp.write_text(identity+'\n')
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(jobs) as pool:
        exe=driver.build(Path(tmp),mode)
        print('Built paired sensor study',mode,flush=True)
        ctl=root/f'control-{mode}.csv'
        if not ctl.exists():
            data=list(pool.map(lambda s:one(exe,s,0,True),CONTROL))
            for r in data:
                check_archive(r)
            write(ctl,data)
        for r in source.read(ctl):
            check_archive(r)
        print('Verified archived outcomes and five digests per control.',flush=True)
        if controls:
            return
        alt=mode=='alt'
        ref=source.read(root/'panel.csv') if alt else None
        tasks=alternate_keys(ref) if alt else KEYS
        if alt:
            lookup={(int(r['seed']),ARMS.index(r['arm'])):r for r in ref}
        folder=root/('reruns' if alt else 'results')
        folder.mkdir(exist_ok=True)
        def execute(key):
            path=folder/f'{key[0]}-{key[1]}.json'
            if path.exists():
                r=json.loads(path.read_text())
                require(list(r)==HEADER and r['seed']==str(key[0]) and r['arm']==ARMS[key[1]],'invalid cache')
            else:
                r=one(exe,*key)
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(r)+'\n')
                tmp.replace(path)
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
        write(root/('alternate.csv' if alt else 'panel.csv'),[complete[k] for k in tasks])
        if alt:
            old=source.read(old_path or HERE.parent/'relative/data/panel.csv')
            by_seed={int(r['seed']):r for r in old if r['arm']=='copy'}
            seeds=[ORIGINS[i] for i in (0,127,255)]
            seeds.extend([s for s in ORIGINS if int(by_seed[s]['active'])][:2])
            anchors=list(pool.map(lambda s:one(exe,s,0),dict.fromkeys(seeds)))
            for r in anchors:
                for k in RECHECK:
                    require(r[k]==by_seed[int(r['seed'])][k],f'new copy mismatch: {k}')
                for k in ('silence','recent'):
                    require(r[k+'_sha256']==r['normal_sha256'],'silent comparison drift')
            write(root/'energy.csv',anchors)
            print('Verified matched energy-only anchors',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=3,choices=range(1,10))
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--controls',action='store_true')
    p.add_argument('--comparison',type=Path)
    a=p.parse_args()
    run(a.out,a.mode,a.jobs,a.controls,a.comparison)
