"""Reproduce the registered two-position causal tests on every rapid replication start."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess

from .. import audit, comparator, describe, functional, run as r
from ..expansion.ledger import census

TRIALS = (*comparator.ARMS,'unrelated','latest','two','without_loss','silent_all')
COLS = [*comparator.COLS,'available']
DESIGN = Path(__file__).with_name('PROTOCOL.md')


def parse(folder, x, flag='all'):
    seed = x['seed']
    for k in ('prefix','entry','entry.prior'):
        r.require(r.digest(folder/k)==x[k.replace('.','_')+'_sha256'],'replayed development')
    phases, branches = [], []
    for line in (folder/'output').read_text().splitlines():
        task, *tail = line.split()
        if task=='phase':
            phases.append(dict(seed=seed,**dict(zip(comparator.PHASE,map(int,tail),strict=True))))
        else:
            r.require(task=='case', 'counter label')
            s,i,*values = map(int,tail)
            frame = folder/f'{s}-{i}'
            branches.append(dict(seed=seed,field=x['field'],shift=s,trial=TRIALS[i],
                **dict(zip(COLS,values,strict=True)),sha256=r.digest(frame),
                prior=r.digest(frame.with_suffix('.prior'))))
    c = census(folder,dict(**x,arm=x['layout']) if 'layout' in x else x,'entry')
    r.require((phases[-1]['active'],phases[-1]['directional'])==
              (c['alive'],c['narrow' if flag=='all' else 'wide']), 'independent entry decode')
    return phases, branches, c


def replay(exe, work, x, flag='all'):
    q = work/x['seed']
    q.mkdir()
    with (q/'errors').open('xb') as err, (q/'output').open('xb') as f:
        subprocess.run([exe,q,x['seed'],x['field'],'3',flag],stdout=f,stderr=err,
                       check=True,timeout=1600)
    return parse(q,x,flag)


def validate_cases(roots, rows, endpoints=None):
    records, summary = {}, {}
    layout = [(x,s,t) for x in roots if int(x['entry_active']) for s in (0,1) for t in TRIALS]
    for (x,s,t), y in zip(layout,rows,strict=True):
        seed = x['seed']
        r.require((y['seed'],y['field'],int(y['shift']),y['trial'])==(seed,x['field'],s,t),'arm identity')
        z = {k:int(y[k]) for k in COLS}
        r.require(min(z.values())>=0 and 1<=z['ticks']<=14400 and z['active']<=512
                  and (z['ticks']==14400 or not z['active'])
                  and z['ticks']<=z['decisions']<=512*z['ticks'] and z['births']*2<=z['decisions']
                  and z['risk']<=z['decisions'] and z['gathers']<=z['decisions']
                  and z['earned']+z['lost']<=7*z['gathers'] and z['paid']<=z['decisions']
                  and z['available']<=z['carriers']<=z['decisions']
                  and z['altered']<=z['decisions'] and z['delta']<=z['eligible']<=z['decisions']
                  and (t=='unrelated' or not z['available']), 'physical or diagnostic counters')
        if t=='replay':
            r.require(not z['altered'], 'intact score change')
            if not s:
                r.require(all(y[k]==x[src] for k,src in (('active','active'),('ticks','challenge_ticks'),
                          ('births','challenge_births'),('sha256','normal_sha256'),
                          ('prior','normal_prior_sha256'))), 'unmodified reference')
            if endpoints is not None:
                base = endpoints[seed,s]
                r.require(all(y[k]==base[k] for k in (*functional.END,'sha256','prior')), 'probe match')
        if t=='unrelated':
            r.require(z['altered']<=z['available'],'sham exposure')
        records[seed,s,t] = z
    for t in TRIALS:
        group = [z for (seed,s,k),z in records.items() if k==t]
        summary[t] = dict(occupied=sum(z['active']>0 for z in group),
                          ticks=sum(z['ticks'] for z in group),
                          altered=sum(z['altered'] for z in group))
    return records,summary


def hit(records,seed):
    pattern = {'replay':True,'only_row':True,'silent_row':False,'row_without_gain':False,
               'other_without_gain':True}
    return all(bool(records[seed,s,t]['active'])==expected
               for s in (0,1) for t,expected in pattern.items())


def check(parent, folder):
    src,roots = functional.inputs(parent/'structure','replication')
    info = r.assist.load(folder/'receipt.json')
    r.require(info['parent']==r.digest(src) and info['design']==r.digest(DESIGN), 'study design')
    for k in ('development','cases','census'):
        r.require(info[k]==r.digest(folder/(k+'.csv')), 'data digest')
    census_rows = audit.rows(folder/'census.csv')
    phases = audit.rows(folder/'development.csv')
    first = {}
    for i,(x,c) in enumerate(zip(roots,census_rows,strict=True)):
        seed = x['seed']
        trace = phases[25*i:25*(i+1)]
        for t,y in zip(range(0,57601,2400),trace,strict=True):
            r.require(y['seed']==seed and int(y['tick'])==t and 0<=int(y['directional'])<=
                      int(y['subtract'])<=int(y['nonempty'])<=int(y['active'])<=512, 'development')
            if int(y['directional']):
                first.setdefault(seed,t)
        r.require(trace[0]['nonempty']=='0' and trace[1]['active']==x['at2400']
                  and trace[2]['active']==x['at4800'] and c['seed']==seed
                  and trace[-1]['active']==x['entry_active']==c['alive']
                  and trace[-1]['directional']==c['narrow'], 'entry')
    r.require(len(phases)==25*len(roots), 'phase count')
    ends = {(y['seed'],int(y['shift'])):y for y in audit.rows(parent/'functional/endpoints.csv')}
    records,summary = validate_cases(roots,audit.rows(folder/'cases.csv'),ends)
    carriers = [x['seed'] for x in census_rows if int(x['narrow'])]
    hits = [s for s in carriers if hit(records,s)]
    n = len(roots)
    m = audit.bits(roots,'entry_active')
    return dict(assigned=n,entrants=m,sampled_first=first,carriers=carriers,hits=hits,
                all_interval=describe.interval(len(hits),n),
                entry_interval=describe.interval(len(hits),m) if m else None,placements=summary)


def assemble(parent, source, out):
    src,roots = functional.inputs(parent/'structure','replication')
    evidence,receipt = [],dict(parent=r.digest(src),design=r.digest(DESIGN),driver=r.digest(Path(__file__)))
    for mode in ('main','alt'):
        path = source/mode
        exe = path/mode
        receipt[mode] = dict(binary=r.digest(exe),sources=r.digest(exe.with_suffix('.sources')))
        evidence.append([parse(path/x['seed'],x) for x in roots])
    r.require(evidence[0]==evidence[1], 'build disagreement')
    traces,branches,counts = zip(*evidence[0])
    out.mkdir(parents=True)
    for k,rows in [('development',sum(traces,[])),('cases',sum(branches,[])),('census',counts)]:
        path = out/(k+'.csv')
        r.table(path, rows)
        receipt[k] = r.digest(path)
    r.emit(out/'receipt.json', receipt)
    r.emit(out/'audit.json', check(parent,out))


def run(work,jobs):
    parent = r.HERE/'data/replication'
    _,roots = functional.inputs(parent/'structure','replication')
    r.require(not work.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    for mode in ('main','alt'):
        dest = work/mode
        exe = r.build(dest,mode,'comparator.cpp')
        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(lambda x: replay(exe,dest,x),roots))
    assemble(parent,work,work/'evidence')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('--jobs', choices=range(1,10), type=int, default=6)
    a = cli.parse_args()
    run(a.work.resolve(),a.jobs)
