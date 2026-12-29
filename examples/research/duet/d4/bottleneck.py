"""Decompose the selected 32-tick failures with reference-controlled copies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess
import time

from . import audit, persistence as p, run as r

SEEDS = ('1141044428','1150340351')
MODES = ('slow','ordinary','silenced')
COLS = ('initial carriers ticks active remaining decisions births risk gathers good bad empty '
        'earned lost paid altered low_stock deaths depleted fatal_bad repeat_bad fatal_repeat '
        'early early_good early_bad early_repeat early_deaths early_depleted early_gathers').split()


def one(exe, work, root):
    seed = root['seed']
    out = work/seed
    out.mkdir()
    with (out/'errors').open('xb') as err:
        raw = subprocess.check_output([exe,out,seed,root['field']],stderr=err,timeout=2400)
    (out/'output').write_bytes(raw)
    for k in ('prefix','entry','entry.prior'):
        r.require(r.digest(out/k)==root[k.replace('.','_')+'_sha256'],'replayed development')
    rows = []
    for line in raw.decode('ascii').splitlines():
        s, lag, width, mode, *values = map(int,line.split())
        key = out/f'{s}-{lag}-{width}-{mode}'
        row = dict(seed=seed,field=root['field'],shift=s,lag=lag,width=width,mode=MODES[mode],
                   **dict(zip(COLS,values,strict=True)),sha256=r.digest(key),
                   prior=r.digest(key.with_suffix('.prior')))
        if lag and width==8 and not mode:
            ref = out/f'{s}-run-14336'
            r.require(r.digest(ref)==row['sha256'] and r.digest(ref.with_suffix('.prior'))==row['prior'],
                      'uninterrupted late comparison')
        rows.append(row)
    return rows


def check(parent, folder):
    p.check(parent)
    path = folder/'trials.csv'
    receipt = r.assist.load(folder/'receipt.json')
    r.require(receipt['parent']==r.digest(parent/'outcomes.csv') and receipt['results']==r.digest(path)
              and receipt['design']==r.digest(r.HERE/'bottleneck.md'),'study provenance')
    roots = {x['seed']:x for x in p.inputs()[0] if x['seed'] in SEEDS}
    baseline = {(x['seed'],int(x['shift']),int(x['schedule']),x['trial']):x
                for x in audit.rows(parent/'outcomes.csv') if x['seed'] in roots and x['schedule'] in ('8','32')}
    rows = audit.rows(path)
    starts, groups = {},{}
    order = product(SEEDS,(0,1),(0,6144),(8,32),MODES)
    for (seed,s,lag,width,mode),x in zip(order,rows,strict=True):
        r.require([x[k] for k in ('seed','field','shift','lag','width','mode')]==
                  [seed,roots[seed]['field'],str(s),str(lag),str(width),mode], 'case order')
        z = {k:int(x[k]) for k in COLS}
        t,n = z['ticks'],z['decisions']
        initial = z['initial'],z['carriers']
        r.require(starts.setdefault((seed,s,lag),initial)==initial, 'same starting census')
        r.require(min(z.values())>=0 and 1<=t<=8192 and (t==8192 or not z['active'])
                  and z['remaining']<=z['active']<=512 and z['carriers']<=z['initial']<=512
                  and t<=n<=512*t and z['births']*2<=n and z['paid']<=n and z['risk']<=n
                  and z['gathers']==z['empty']+z['good']+z['bad']<=n
                  and z['good']<=z['earned']<=7*z['good'] and z['bad']<=z['lost']<=7*z['bad']
                  and z['active']==z['initial']+z['births']-z['deaths']
                  and z['fatal_repeat']<=z['fatal_bad']<=z['depleted']<=z['deaths']<=n
                  and z['fatal_repeat']<=z['repeat_bad']<=z['bad']
                  and z['early_depleted']<=min(z['early_deaths'],z['depleted'])
                  and z['early_deaths']<=z['deaths'] and z['early']<=min(512*512,n)
                  and z['early_good']<=z['earned'] and z['early_bad']<=z['lost']
                  and z['early_repeat']<=z['repeat_bad'] and z['early_gathers']<=z['gathers']
                  and (mode=='silenced' or z['altered']==0), 'ledger')
        if not lag and mode!='ordinary':
            ref = baseline[seed,s,width,'intact' if mode=='slow' else 'silenced']
            r.require(all(x[k]==ref[k] for k in (*audit.COLS,'low_stock','sha256','prior','altered')),
                      'early control drift')
        groups.setdefault((lag,width,mode),[]).append(z)
    return [dict(lag=k[0],width=k[1],mode=k[2],copies=len(group),
                 occupied=sum(v['active']>0 for v in group),
                 **{col:sum(v[col] for v in group) for col in COLS})
            for k,group in groups.items()]


def run(parent, work, mode, jobs):
    p.check(parent)
    r.require(not work.is_relative_to(r.REPO),'external only')
    roots = {x['seed']:x for x in p.inputs()[0] if x['seed'] in SEEDS}
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work,mode,'bottleneck.cpp')
    start = time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(lambda seed:one(exe,work,roots[seed]),SEEDS))
    r.table(work/'trials.csv',sum(results,[]))
    r.emit(work/'receipt.json',dict(mode=mode,jobs=jobs,parent=r.digest(parent/'outcomes.csv'),
           design=r.digest(r.HERE/'bottleneck.md'),driver=r.digest(Path(__file__)),
           sources=r.digest(exe.with_suffix('.sources')),binary=r.digest(exe),
           build_seconds=start-t0,elapsed=time.monotonic()-start,results=r.digest(work/'trials.csv')))
    r.table(work/'groups.csv',check(parent,work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent',type=Path)
    cli.add_argument('work',type=Path)
    cli.add_argument('--mode',choices=('main','alt'),default='main')
    cli.add_argument('--jobs',choices=(1,2),type=int,default=2)
    a = cli.parse_args()
    run(a.parent.resolve(),a.work.resolve(),a.mode,a.jobs)
