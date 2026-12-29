"""Separate contributions of pre-existing and newly born comparison carriers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import time

from . import audit, functional, run as r
from .expansion import causal

SEED='1169510073'
DESIGN=r.HERE/'minority.md'
ARMS=('intact','minus_extra','narrow','wide','originals','descendants','gather_rest','other')
COLS=[*audit.COLS,*('altered first before after original early late early_changes late_changes '
                     'born first_birth terminal retained').split()]
KNOWN=(0,16)


def inputs(parent):
    hashes={}
    trials={}
    for kind in causal.FLAGS:
        path=parent/'b05'/kind
        info=causal.verify(parent,'b05',kind,path)
        r.require((SEED in info['hits'])==(kind=='narrow'),'replicate exception')
        hashes[kind]=r.digest(path/'cases.csv')
        for x in audit.rows(path/'cases.csv'):
            if x['seed']==SEED and x['trial'] in ('replay','only_row'):
                key=(16*int(x['shift']),'intact' if x['trial']=='replay' else kind)
                previous=trials.setdefault(key,x)
                r.require(all(previous[k]==x[k] for k in (*audit.COLS,'sha256','prior')),
                          'narrow and wide reference mismatch')
        entry,=(x for x in audit.rows(path/'census.csv') if x['seed']==SEED)
        r.require([int(entry[k]) for k in ('narrow','wide','beyond','multiple')]==[434,434,2,2],
                  'initial overlap')
    file,roots=functional.inputs(parent/'b05','b05')
    hashes['results']=r.digest(file)
    ref,=(x for x in roots if x['seed']==SEED)
    return hashes,ref,trials


def one(exe, work, start, offsets):
    dst=work/str(offsets[0])
    dst.mkdir()
    with tempfile.TemporaryDirectory(dir=dst) as name, (dst/'stderr').open('xb') as err:
        root=Path(name)
        raw=subprocess.check_output([exe,root,SEED,start['field'],*map(str,offsets)],stderr=err,timeout=4200)
        (dst/'raw').write_bytes(raw)
        for k in ('prefix','entry','entry.prior'):
            r.require(r.digest(root/k)==start[k.replace('.','_')+'_sha256'],'replayed development')
        rows=[]
        order=[(s,c) for s in offsets for c in range(len(ARMS))]
        for line,(s,c) in zip(raw.decode('ascii').splitlines(),order,strict=True):
            offset,code,*values=map(int,line.split())
            r.require((offset,code)==(s,c),'native order')
            key=root/f'{s}-{c}'
            x=dict(zip(COLS,values,strict=True))
            rows.append(dict(seed=SEED,field=start['field'],offset=s,trial=ARMS[c],**x,
                             sha256=r.digest(key),prior=r.digest(key.with_suffix('.prior'))))
    return rows


def check(parent,folder):
    hashes,start,controls=inputs(parent)
    rec=r.assist.load(folder/'receipt.json')
    r.require(rec['parent']==hashes and rec['design']==r.digest(DESIGN)
              and rec['primary']==r.digest(folder/'copies.csv') and
              rec['alternate']==r.digest(folder/'replay.csv') and
              rec['main']['binary']!=rec['alt']['binary'] and
              rec['native']==r.digest(r.HERE/'minority.cpp') and rec['driver']==r.digest(Path(__file__)),
              'design or replay')
    data=audit.rows(folder/'copies.csv')
    r.require([x for x in data if int(x['offset']) in KNOWN]==audit.rows(folder/'replay.csv'),
              'alternate builds')
    refs={}
    report={'known':{},'other':{}}
    layout=[(s,t) for s in range(32) for t in ARMS]
    for (s,t),x in zip(layout,data,strict=True):
        r.require([x[k] for k in ('seed','field','offset','trial')]==
                  [SEED,start['field'],str(s),t], 'case order')
        z={k:int(x[k]) for k in COLS}
        n,h=z['decisions'],z['ticks']
        r.require(min(z[k] for k in (*audit.COLS,'altered'))>=0 and 1<=h<=14400 and h<=n<=512*h
                  and 0<=z['terminal']<=z['active']<=512 and (h==14400 or not z['active'])
                  and 0<=z['retained']<=z['active'] and z['active']-z['retained']<=z['births']
                  and z['births']*2<=n and z['risk']<=n and z['paid']<=n and z['gathers']<=n
                  and z['earned']+z['lost']<=7*z['gathers'] and
                  (x['prior']==r.sha256(b'').hexdigest())==(not z['active']), 'physical outcomes')
        r.require(0<=z['early_changes']<=z['early']<=2*h and 0<=z['late_changes']<=z['late']
                  and z['early']+z['late']<=n and z['early_changes']+z['late_changes']==z['altered']
                  and 0<=z['born']<=z['births'] and z['terminal']<=2+z['born']
                  and ((0<=z['first_birth']<h) if z['born'] else z['first_birth']==-1)
                  and (t!='originals' or not z['late_changes'])
                  and (t!='descendants' or not z['early_changes']), 'carrier ledger')
        if (s,t) in controls:
            r.require(all(controls[s,t][k]==x[k] for k in (*audit.COLS,'sha256','prior')),
                      'exposed replay')
        ref='intact' if t in ARMS[:2] else 'narrow'
        if t==ref:
            refs[s,ref]=x
            r.require(not z['altered'], 'reference score')
        base=refs[s,ref]
        if z['first']>=0:
            r.require(z['first']<min(h,int(base['ticks'])) and 0<=z['before']<7 and
                      0<=z['after']<7 and z['before']!=z['after'] and z['altered'] and
                      z['original'] in (0,1) and (z['early_changes'] if z['original'] else
                      z['late_changes'] and 0<=z['first_birth']<z['first']), 'first change')
        else:
            r.require(z['first']==z['before']==z['after']==z['original']==-1 and
                      all(x[k]==base[k] for k in (*audit.COLS,'sha256','prior')), 'no divergence')
        section=report['known' if s in KNOWN else 'other']
        cell=section.setdefault(t,dict(alive=[],loss=[],rescue=[],no_action_change=0,
                                      original_first=0,no_score_change=0))
        cell['no_action_change']+=z['first']==-1
        cell['original_first']+=z['original']==1
        cell['no_score_change']+=not z['altered']
        if z['active']:
            cell['alive'].append(s)
            if not int(base['active']):
                cell['rescue'].append(s)
        elif int(base['active']):
            cell['loss'].append(s)
    return dict(seed=SEED,cases=len(data),**report)


def run(parent,work,jobs):
    hashes,start,_=inputs(parent)
    r.require(not work.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    rec=dict(parent=hashes,design=r.digest(DESIGN),driver=r.digest(Path(__file__)),jobs=jobs,
             native=r.digest(r.HERE/'minority.cpp'))
    for mode in ('main','alt'):
        dst=work/mode
        t0=time.monotonic()
        exe=r.build(dst,mode,'minority.cpp')
        t1=time.monotonic()
        batches=([range(i,i+4) for i in range(0,32,4)] if mode=='main' else [KNOWN])
        rows=[]
        with ThreadPoolExecutor(jobs) as pool:
            for group in pool.map(lambda offsets:one(exe,dst,start,offsets),batches):
                rows.extend(group)
                print(mode,len(rows),round(time.monotonic()-t1,1),flush=True)
        path=work/('copies.csv' if mode=='main' else 'replay.csv')
        r.table(path,rows)
        rec[mode]=dict(sources=r.digest(exe.with_suffix('.sources')),binary=r.digest(exe),
                       build_seconds=t1-t0,elapsed=time.monotonic()-t1)
        rec['primary' if mode=='main' else 'alternate']=r.digest(path)
    r.emit(work/'receipt.json',rec)
    r.emit(work/'audit.json',check(parent,work))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent',type=Path)
    cli.add_argument('work',type=Path)
    cli.add_argument('--jobs',type=int,choices=range(1,9),default=2)
    a=cli.parse_args()
    run(a.parent.resolve(),a.work.resolve(),a.jobs)
