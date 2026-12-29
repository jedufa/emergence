"""Balanced temporal exposure on copies of all 15 historical rapid entrants."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

from . import audit, functional, run as r
from .replication import contrast

COHORTS = ('discovery','replication')
SCHEDULES = ('1','2','4','8','16','32','reordered','split')
CODES = {0:'intact',7:'latest',4:'silenced'}
COLS = ['hazards','repeats','changes',*audit.COLS,'carriers','altered','low_stock']
DESIGN = r.HERE/'persistence.md'
HORIZON = 8192


def inputs():
    roots, ends, parents = [], {}, {}
    for cohort in COHORTS:
        parent = r.HERE/'data'/cohort
        src,rows = functional.inputs(parent/'structure',cohort)
        path = parent/'functional/endpoints.csv'
        info = r.assist.load(path.with_name('receipt.json'))
        r.require(info['parent']==r.digest(src) and info[path.name]==r.digest(path),'source endpoints')
        parents[cohort] = [r.digest(src),r.digest(path)]
        roots.extend(dict(cohort=cohort,**x) for x in rows if int(x['entry_active']))
        for x in audit.rows(path):
            ends[x['seed'],int(x['shift'])]=x
    r.require(len(ends)==2*len(roots)==30,'entrant coverage')
    return roots,ends,parents


def one(exe, work, x, ends):
    seed = x['seed']
    path = work/seed
    path.mkdir()
    with (path/'errors').open('xb') as err:
        raw = subprocess.check_output([exe,path,seed,x['field']],stderr=err,timeout=2400)
    (path/'output').write_bytes(raw)
    for k in ('prefix','entry','entry.prior'):
        r.require(r.digest(path/k)==x[k.replace('.','_')+'_sha256'],'replayed development')
    rows = []
    matched = []
    for line in raw.decode('ascii').splitlines():
        task, *tail = line.split()
        s = int(tail[0])
        if task=='case':
            key = path/f'{s}-0'
            old = ends[seed,s]
            vals = dict(zip(contrast.COLS,tail[2:],strict=True))
            r.require(tail[1]=='0' and all(vals[k]==old[k] for k in functional.END) and
                      r.digest(key)==old['sha256'] and r.digest(key.with_suffix('.prior'))==old['prior'],
                      'full control replay')
            matched.append(s)
            continue
        r.require(task=='trial','schedule')
        i,k,*values = map(int,tail[1:])
        key = path/f'{s}-{i}-{k}'
        rows.append(dict(cohort=x['cohort'],seed=seed,field=x['field'],shift=s,schedule=SCHEDULES[i],
                         trial=CODES[k],**dict(zip(COLS,values,strict=True)),
                         sha256=r.digest(key),prior=r.digest(key.with_suffix('.prior'))))
    r.require(matched==[0,1], 'both full controls')
    return rows


def check(folder):
    roots,ends,parents = inputs()
    receipt = r.assist.load(folder/'receipt.json')
    r.require(receipt['parent']==parents and receipt['design']==r.digest(DESIGN) and
              receipt['outcomes']==r.digest(folder/'outcomes.csv'), 'persistence provenance')
    data = audit.rows(folder/'outcomes.csv')
    sequence = [(x,s,d,trial) for x in roots for s in (0,1) for d in SCHEDULES for trial in CODES.values()]
    lookup,exposure = {},{}
    for (x,s,d,trial),y in zip(sequence,data,strict=True):
        seed = x['seed']
        r.require([y[k] for k in ('seed','field','cohort','shift','schedule','trial')]==
                  [seed,x['field'],x['cohort'],str(s),d,trial], 'coverage')
        z = {k:int(y[k]) for k in COLS}
        t,n = z['ticks'],z['decisions']
        r.require(min(z.values())>=0 and 1<=t<=HORIZON and z['active']<=512
                  and (not z['active'] or t==HORIZON) and t<=n<=t*512
                  and 2*z['births']<=n and z['risk']<=n and z['paid']<=n
                  and z['gathers']<=n and z['earned']+z['lost']<=7*z['gathers']
                  and z['altered']<=n and z['low_stock']<=n and z['carriers']<=n
                  and (trial!='intact' or not z['altered'])
                  and (trial!='silenced' or z['altered']<=z['carriers'])
                  and z['hazards']==int(x['hazards_high'])
                  and z['changes']<=1024*(HORIZON-1-z['repeats'])
                  and (y['prior']==r.sha256(b'').hexdigest())==(not z['active']), 'physical outcomes')
        pair = z['repeats'],z['changes']
        r.require(exposure.setdefault((seed,d),pair)==pair, 'exposure mismatch')
        if d!='split':
            dwell=8 if d=='reordered' else int(d)
            r.require(z['repeats']==HORIZON-HORIZON//dwell,'planned repeats')
        if d=='8' and trial=='intact':
            old = ends[seed,s]
            if int(old['ticks'])<=HORIZON:
                r.require(all(old[k]==y[k] for k in (*functional.END,'sha256','prior')), 'short endpoint')
            else:
                r.require(z['active']>0,'missing survivor')
        lookup[seed,s,d,trial] = z
    out = {}
    for d in SCHEDULES:
        by_arm = {}
        for trial in CODES.values():
            positive = [[seed,s] for (seed,s,schedule,t),z in lookup.items()
                        if schedule==d and t==trial and z['active']]
            by_arm[trial] = dict(copies=len(positive),founders=len(set(x[0] for x in positive)),
                                 both=sum([s,0] in positive and [s,1] in positive for s,_ in positive)//2,
                                 occupied=positive)
        changes = sum(exposure[x['seed'],d][1] for x in roots)
        by_arm['fraction_hazard_flips'] = changes/(len(roots)*1024*(HORIZON-1))
        out[d]=by_arm
    return dict(assigned=128,entrants=len(roots),cases=len(data),schedules=out,
                ticks=sum(z['ticks'] for z in lookup.values()),
                decisions=sum(z['decisions'] for z in lookup.values()))


def run(work, mode, jobs):
    roots,ends,parents = inputs()
    r.require(not work.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    t0 = time.monotonic()
    exe = r.build(work,mode,'persistence.cpp')
    start = time.monotonic()
    rows = {}
    def task(x):
        result = one(exe,work,x,ends)
        print(x['seed'],round(time.monotonic()-start,1),flush=True)
        return x['seed'], result
    # Longest reference cases first. Restore plan order for publication.
    with ThreadPoolExecutor(jobs) as pool:
        rows.update(pool.map(task,sorted(roots,key=lambda x:-int(x['ticks']))))
    r.table(work/'outcomes.csv',[y for x in roots for y in rows[x['seed']]])
    r.emit(work/'receipt.json',dict(mode=mode,jobs=jobs,parent=parents,design=r.digest(DESIGN),
           driver=r.digest(Path(__file__)),sources=r.digest(exe.with_suffix('.sources')),
           binary=r.digest(exe),build_seconds=start-t0,elapsed=time.monotonic()-start,
           outcomes=r.digest(work/'outcomes.csv')))
    r.emit(work/'audit.json',check(work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('--mode', choices=('main','alt'), default='main')
    cli.add_argument('--jobs', choices=range(1,10), type=int, default=3)
    a = cli.parse_args()
    run(a.work.resolve(),a.mode,a.jobs)
