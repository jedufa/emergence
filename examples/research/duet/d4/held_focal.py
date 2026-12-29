"""Last-block follow-up. The native assay and sampling rule are frozen."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import time

from . import audit, focal as f, run as r
from .expansion import causal

SEEDS=['1189257667','1189946885']


def parents(root):
    folder=root/'b16'
    table=folder/'results.csv'
    rows=[x for x in audit.rows(table) if x['arm']=='rotating_scattered' and int(x['active'])]
    r.require([x['seed'] for x in rows]==SEEDS and r.digest(table)==
              r.assist.load(folder/'receipt.json')['results_sha256'],'last block selection')
    return rows


def protocol(root):
    return dict(parent=r.digest(root/'b16/results.csv'),
                sources={k:r.digest(r.HERE/k) for k in
                         ('held_focal.md','held_focal.py','focal.md','focal.cpp','focal.py')})


def check(root,work):
    info=r.assist.load(work/'receipt.json')
    rows=parents(root)
    table=work/'communities.csv'
    r.require(info['inputs']==protocol(root) and info['main']['tapes']==info['alt']['tapes']
              and set(info['main']['tapes'])==set(SEEDS) and info['main']['binary']!=info['alt']['binary']
              and info['table']==r.digest(table),'follow-up identity')
    folder=root/'b16/narrow'
    causal.verify(root,'b16','narrow',folder)
    refs={(x['seed'],x['shift']):x for x in audit.rows(folder/'cases.csv') if x['trial']=='replay'}
    it=iter(audit.rows(table))
    totals={}
    for p,s in f.PAIRS:
        for x in rows:
            seed=x['seed']
            ref=refs[seed,str(s)]
            r.require(info['main']['tapes'][seed][1+2*s:3+2*s]==[ref['sha256'],ref['prior']],
                      'shifted intact replay')
            for name in f.MODES.values():
                y=next(it)
                r.require(list(y)==f.KEYS+f.LIFE+f.EVENTS and [y[k] for k in f.KEYS]==
                          ['b16',seed,str(p),str(s),name,'32'],'allocation')
                z=Counter({k:int(y[k]) for k in f.LIFE+f.EVENTS})
                n=z['ticks']
                r.require(min(z.values())>=0 and 32<=n<=512*32 and
                          max(z['paid'],z['children'],z['moves']+z['gathers']+z['attacks'])<=n
                          and z['gains']<=z['earned']<=7*z['gains']<=7*z['gathers'] and
                          z['lost']<=7*(z['gathers']-z['gains']) and
                          z['altered']<=z['available']<=n and
                          max(z['lives_up']+z['lives_down'],z['births_up']+z['births_down'])
                          <=z['diverged']<=z['changed']<=z['exposed']<=32 and
                          z['changed']<=z['altered'] and z['exposed']<=z['available'] and
                          (name!='silent_row' or z['available']==n),'physical ledger')
                if name=='intact':
                    r.require(z['available']==0,'altered reference')
                    intact=z
                diff=intact['children']-z['children']
                r.require((z['diverged'] or all(intact[k]==z[k] for k in f.LIFE)) and
                          (not diff or z['births_up' if diff>0 else 'births_down']),'paired births')
                dst=totals.setdefault(str(p),{}).setdefault(name,Counter())
                dst.update(z)
                dst.update(intact_minus_births=diff,more=int(diff>0),fewer=int(diff<0))
    r.require(next(it,None) is None,'unassigned treatment')
    return totals


def run(root,work):
    r.require(not work.is_relative_to(r.REPO),'external only')
    rows=parents(root)
    work.mkdir(parents=True)
    rec=dict(inputs=protocol(root))
    traces={}
    for mode in ('main','alt'):
        exe=r.build(work,mode,'focal.cpp')
        begin=time.monotonic()
        tapes={}
        for x in rows:
            seed=x['seed']
            folder=work/(mode+'-traces')/seed
            folder.mkdir(parents=True)
            with (folder/'raw').open('xb') as out,(folder/'stderr').open('xb') as err:
                subprocess.run([exe,folder,seed,x['field']],stdout=out,stderr=err,
                               timeout=3600,check=True)
            for k in ('prefix','entry','entry.prior'):
                r.require(r.digest(folder/k)==x[k.replace('.','_')+'_sha256'],'development drift')
            tape=[r.digest(folder/k) for k in ('raw','0','0.prior','1','1.prior')]
            r.require(tape[1:3]==[x['normal_sha256'],x['normal_prior_sha256']],'intact control')
            tapes[seed]=tape
            parsed=f.parse(folder,'b16',seed)
            r.require(traces.setdefault(seed,parsed)==parsed,'build drift')
            print(mode,seed,round(time.monotonic()-begin,1),flush=True)
        rec[mode]=dict(sources=r.digest(exe.with_suffix('.sources')),binary=r.digest(exe),tapes=tapes)
    r.require(rec['main']['tapes']==rec['alt']['tapes'],'private trace mismatch')
    rows=[row for i in range(len(f.PAIRS)) for s in SEEDS for row in traces[s][4*i:4*i+4]]
    r.table(work/'communities.csv',rows)
    rec['table']=r.digest(work/'communities.csv')
    r.emit(work/'receipt.json',rec)
    r.emit(work/'audit.json',check(root,work))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('work',type=Path)
    a=cli.parse_args()
    run(a.source.resolve(),a.work.resolve())
