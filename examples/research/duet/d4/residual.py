"""Follow time-structure misses with independent branch controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

from . import audit, persistence as p, run as r
from .review import blind, measure

ARMS = ('intact','latest','two','three','six','constant','no_loss','no_gain','no_bite','silent','no_subtract')
OFFSETS = (0,16,8,24)
COLS = [*audit.COLS,'altered','first','before','after','meal']
SOURCE = r.HERE/'data/persistence'


def select():
    p.check(SOURCE)
    roots = p.inputs()[0]
    rows = audit.rows(SOURCE/'outcomes.csv')
    def live(arm):
        return {int(x['seed']):int(any(y['seed']==x['seed'] and y['schedule']=='32' and
                    y['trial']==arm and int(y['active']) for y in rows)) for x in roots}
    detector=measure(live('intact'),live('latest'))
    case, = detector['misses']
    order = sorted((int(x['seed']) for x in roots),key=lambda s:blind(dict(seed=s)))
    other = next(s for s in order if s!=case)
    source = {int(x['seed']):x for x in roots}
    return [source[case],source[other]],dict(investigator=detector,case=case,control=other,blind_order=order)


def one(exe, work, x):
    seed = x['seed']
    out = work/seed
    out.mkdir()
    with (out/'errors').open('xb') as err:
        raw = subprocess.check_output([exe,out,seed,x['field']],stderr=err,timeout=2400)
    (out/'output').write_bytes(raw)
    for k in ('prefix','entry','entry.prior'):
        r.require(r.digest(out/k)==x[k.replace('.','_')+'_sha256'],'replayed development')
    rows = []
    for line in raw.decode('ascii').splitlines():
        offset,code,*values = map(int,line.split())
        key = out/f'{offset}-{code}'
        short = out/(key.name+'-short')
        if not short.is_file():
            r.require(values[0]<8192,'missing short state')
            short=key
        rows.append(dict(seed=seed,field=x['field'],offset=offset,trial=ARMS[code],
                   **dict(zip(COLS,values,strict=True)),sha256=r.digest(key),
                   prior=r.digest(key.with_suffix('.prior')),short=r.digest(short),
                   short_prior=r.digest(short.with_suffix('.prior'))))
    return rows


def check(folder):
    roots,report = select()
    receipt=r.assist.load(folder/'receipt.json')
    r.require(receipt['parent']==r.digest(SOURCE/'outcomes.csv') and
              receipt['design']==r.digest(r.HERE/'residual.md') and
              receipt['results']==r.digest(folder/'readouts.csv'), 'study provenance')
    baseline={(x['seed'],int(x['shift'])*16,x['trial']):x for x in audit.rows(SOURCE/'outcomes.csv')
              if x['schedule']=='32'}
    layout=[(x,s,t) for x in roots for s in OFFSETS for t in ARMS]
    counts={x['seed']:{t:[] for t in ARMS} for x in roots}
    for (x,s,t),y in zip(layout,audit.rows(folder/'readouts.csv'),strict=True):
        r.require([y[k] for k in ('seed','field','offset','trial')]==
                  [x['seed'],x['field'],str(s),t],'trial order')
        z = {k:int(y[k]) for k in COLS}
        n,h = z['decisions'],z['ticks']
        r.require(min(z[k] for k in COLS[:-4])>=0 and 1<=h<=14400 and h<=n<=512*h
                  and z['active']<=512 and (h==14400 or not z['active'])
                  and z['births']*2<=n and z['altered']<=n and z['risk']<=n
                  and z['gathers']<=n and z['earned']+z['lost']<=7*z['gathers']
                  and z['paid']<=n and abs(z['meal'])<=7 and (t!='intact' or not z['altered']),
                  'trial counters')
        if z['first']>=0:
            r.require(z['first']<h and 0<=z['before']<7 and 0<=z['after']<7
                      and z['before']!=z['after'] and z['altered'], 'first divergence')
        else:
            r.require(z['first']==z['before']==z['after']==-1 and not z['meal'], 'no divergence')
        if not s%16 and t in ('intact','latest','no_subtract'):
            old=baseline[x['seed'],s,'silenced' if t=='no_subtract' else t]
            r.require(y['short']==old['sha256'] and y['short_prior']==old['prior'],'8,192 replay')
        if z['active']:
            counts[x['seed']][t].append(s)
    return dict(**report,surviving=counts)


def run(work, mode, jobs):
    roots,_=select()
    r.require(not work.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    t0=time.monotonic()
    exe=r.build(work,mode,'residual.cpp')
    start=time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        results=list(pool.map(lambda x:one(exe,work,x),roots))
    r.table(work/'readouts.csv',sum(results,[]))
    r.emit(work/'receipt.json',dict(mode=mode,jobs=jobs,parent=r.digest(SOURCE/'outcomes.csv'),
           design=r.digest(r.HERE/'residual.md'),driver=r.digest(Path(__file__)),
           sources=r.digest(exe.with_suffix('.sources')),binary=r.digest(exe),
           build_seconds=start-t0,elapsed=time.monotonic()-start,results=r.digest(work/'readouts.csv')))
    r.emit(work/'audit.json',check(work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    cli.add_argument('--mode',choices=('main','alt'),default='main')
    cli.add_argument('--jobs',choices=(1,2),type=int,default=2)
    a = cli.parse_args()
    run(a.work.resolve(),a.mode,a.jobs)
