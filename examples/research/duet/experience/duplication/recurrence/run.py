"""Evolve self-connections in the paired, energy-only copy panel on CPU."""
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
from examples.research.duet.experience.duplication.recurrence import driver
from examples.research.duet.experience.duplication.relative import run as source
from examples.research.duet.experience.duplication.feedback.run import CONTROL,RECHECK

require=source.require
ORIGINS=source.ORIGINS
ARMS=['copy','self']
OUTCOMES=['normal','third','seventh','reset','off']
HEADER=('seed arm at2400 at4800 ticks decisions births paid growths points eligible diagonal_copies checks '
        'active width deep cap connected positive negative replay_checks sampled eligible_lag7 no_loop '
        'hidden_delta score_delta action_delta late late_actions first_delta gather_rest probes changes').split()+[
    a+'_'+k for a in OUTCOMES for k in source.old.MEASURES]+[
    k+'_sha256' for k in ('prefix','entry',*OUTCOMES)]+[
    k+'_prior_sha256' for k in ('entry',*OUTCOMES)]
WITNESS=('seed agent slot decision age actual alternative gain oldest_first prefix factual_hidden '
         'altered_hidden native_scores factual_adjustments altered_adjustments first_strand second_strand').split()


def one(exe,seed,arm,control=False,keep=None):
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'frame' if keep is None else keep
        result=subprocess.run([exe,path],input=f'{seed} {arm} {int(control)}\n',
                              capture_output=True,text=True)
        require(not result.returncode,f'{seed} {arm} exit {result.returncode} {result.stderr[-1100:]}')
        row,*witness=csv.reader(result.stdout.splitlines())
        require(row[:2]==[str(seed),str(arm)] and len(row)==len(HEADER)-13,
                f'driver schema: {len(row)}, expected {len(HEADER)-13}')
        row[1]=ARMS[arm]
        names=['.entry','.0','.1','.2','.3','.4']
        for suffix in ['',*names,*[s+'.prior' for s in names]]:
            f=Path(str(path)+suffix)
            if control and suffix in ('.3','.4','.2.prior','.3.prior','.4.prior'):
                require(not f.exists(),'unexpected endpoint')
                row.append('')
                continue
            data=f.read_bytes()
            if not suffix.endswith('.prior'):
                require(len(data)>=265472,'incomplete frame')
            row.append(sha256(data).hexdigest())
        rec=dict(zip(HEADER,row,strict=True))
        require(len(witness)==int(int(rec['first_delta'])>0),'wrong witness count')
        event=dict(zip(WITNESS,[str(seed),*witness[0]],strict=True)) if witness else {}
        return rec,event


def check_archive(r):
    ref=next(x for x in source.read(HERE.parent/'data/panel.csv')
             if x['seed']==r['seed'] and x['mode']=='1')
    for k in [*RECHECK,'probes','changes']:
        require(r[k]==ref[k],f'archived {k} drift {r[k]} vs {ref[k]}')
    for k in (*source.old.MEASURES,'sha256'):
        require(r['seventh_'+k]==ref['remove_'+k],f'archived mark control drift {k}')


def write(path,rows,header=HEADER):
    if path.exists():
        require(source.read(path)==rows,'output drift')
        return
    with path.open('x',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=header,lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def selections(rows):
    seeds=[ORIGINS[i] for i in (0,127,255)]
    seeds.extend([int(x['seed']) for x in rows if int(x['active'])][:2])
    return list(dict.fromkeys(seeds))


def run(root,mode,jobs,controls,old_path=None):
    root.mkdir(exist_ok=True)
    identity=sha256(b''.join((HERE/f).read_bytes() for f in (
        'experiment.cpp','driver.py','PROTOCOL.md','../relative/seeds.txt'))).hexdigest()
    stamp=root/'identity.txt'
    if stamp.exists():
        require(stamp.read_text()==identity+'\n','changed source or assignment')
    else:
        stamp.write_text(identity+'\n')
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(jobs) as pool:
        exe=driver.build(Path(tmp),mode)
        print('Built self-connection comparison',mode,flush=True)
        ctl=root/f'control-{mode}.csv'
        if not ctl.exists():
            data=list(pool.map(lambda s:one(exe,s,0,True)[0],CONTROL))
            for r in data:
                check_archive(r)
            write(ctl,data)
        for r in source.read(ctl):
            check_archive(r)
        print('Verified both historical controls.',flush=True)
        if controls:
            return
        alt=mode=='alt'
        ref=source.read(root/'panel.csv') if alt else None
        tasks=selections(ref) if alt else ORIGINS
        if alt:
            lookup={int(r['seed']):r for r in ref}
            events={int(e['seed']):e for e in source.read(root/'witnesses.csv')}
        folder=root/('reruns' if alt else 'results')
        folder.mkdir(exist_ok=True)
        def execute(key):
            path=folder/f'{key}.json'
            if path.exists():
                row,event=json.loads(path.read_text())
                require(list(row)==HEADER and row['seed']==str(key) and row['arm']=='self','invalid cache')
            else:
                row,event=one(exe,key,1)
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps((row,event))+'\n')
                tmp.replace(path)
            if alt:
                require(row==lookup[key] and event==events.get(key,{}),f'build drift {key}')
            return row,event
        start=time.monotonic()
        fs={pool.submit(execute,k):k for k in tasks}
        complete={}
        for i,future in enumerate(as_completed(fs),1):
            complete[fs[future]]=future.result()
            if i%8==0 or i==len(tasks):
                print(f'{mode} {i}/{len(tasks)} in {time.monotonic()-start:.1f} s',flush=True)
        write(root/('alternate.csv' if alt else 'panel.csv'),[complete[k][0] for k in tasks])
        write(root/('alternate-witnesses.csv' if alt else 'witnesses.csv'),
              [complete[k][1] for k in tasks if complete[k][1]],WITNESS)
        if alt:
            old=[x for x in source.read(old_path or HERE.parent/'relative/data/panel.csv') if x['arm']=='copy']
            by_seed={int(r['seed']):r for r in old}
            anchors=list(pool.map(lambda s:one(exe,s,0)[0],selections(old)))
            for r in anchors:
                for k in [*RECHECK,'probes','changes']:
                    require(r[k]==by_seed[int(r['seed'])][k],f'new copy mismatch: {k}')
                for k in ('seventh','reset','off'):
                    require(r[k+'_sha256']==r['normal_sha256'],'disabled loop drift')
            write(root/'copy.csv',anchors)
            print('Verified matched copy anchors',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=3,choices=range(1,10))
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--controls',action='store_true')
    p.add_argument('--comparison',type=Path)
    a=p.parse_args()
    run(a.out,a.mode,a.jobs,a.controls,a.comparison)
