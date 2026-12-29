"""Estimate useful pressure ranges without modifying any expansion population."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile
import time

from . import audit, describe, functional, garden_verify, run as r
from .expansion import ledger
from .review import blind, measure

LEVELS = tuple(range(144,385,48))
MODES = ('intact','latest')
PANELS = {'calibration':('b01','b02','b03','b04'), 'check':('b05','b06','b07','b08')}
DESIGN = r.HERE/'gradient.md'
COUNTS = [*audit.COLS,*('at512 at2400 retained altered revisits returns relocated good bad empty '
                        'returning_yield').split()]


def parents(source, panel):
    hashes,starts={},[]
    for block in PANELS[panel]:
        folder = source/block
        ledger.check(folder,block)
        path,roots = functional.inputs(folder,block)
        hashes[block] = r.digest(path)
        starts.extend(dict(block=block,**x) for x in roots)
    keys = [x[k] for x in starts for k in ('seed','field')]
    r.require(len(set(keys))==len(keys)==1024,'paired identifiers')
    return hashes,starts


@lru_cache(maxsize=2048)
def hazard_counts(field):
    ranks = [garden_verify.fold(garden_verify.draw((int(field),1),0xd4000001,k,0))&1023
             for k in range(256)]
    return {level:4*sum(q<level for q in ranks) for level in LEVELS}


def choose(counts, n):
    r.require(n and set(counts)==set(LEVELS) and all(0<=c<=n for c in counts.values()),'calibration range')
    return min(LEVELS,key=lambda p:(abs(2*counts[p]-n),p))


def grid(panel, prior):
    if panel=='calibration':
        return LEVELS
    return tuple(sorted({prior['selected'],384}))


def validate(x,row,level,mode):
    n0=int(x['entry_active'])
    r.require(all(row[k]==x[k] for k in ('block','seed','field','entry_active')) and
              int(row['level'])==level and row['mode']==mode and
              int(row['hazards'])==hazard_counts(x['field'])[level], 'assignment or physical field')
    z={k:int(row[k]) for k in COUNTS}
    if not n0:
        r.require(not any(z.values()) and not row['sha256'] and not row['prior'],'no entry')
        return z
    t,n=z['ticks'],z['decisions']
    r.require(min(z[k] for k in COUNTS if k!='returning_yield')>=0 and 1<=t<=14400 and t<=n<=512*t and
              z['active']<=512 and (not z['active'] or t==14400) and
              bool(z['at512'])==(t>512) and bool(z['at2400'])==(t>2400) and
              max(z['at512'],z['at2400'])<=512 and z['retained']<=min(n0,z['active']) and
              z['active']-z['retained']<=z['births'] and 2*z['births']<=n and
              max(z['risk'],z['paid'],z['altered'],z['relocated'])<=n and
              z['returns']<=z['revisits']<=z['gathers']==z['empty']+z['good']+z['bad']<=n and
              z['good']<=z['earned']<=7*z['good'] and z['bad']<=z['lost']<=7*z['bad'] and
              abs(z['returning_yield'])<=7*z['returns'] and (mode=='latest' or not z['altered']) and
              all(len(row[k])==64 and bytes.fromhex(row[k]) for k in ('sha256','prior')) and
              (row['prior']==r.sha256(b'').hexdigest())==(not z['active']), 'physical rows')
    if level==384 and mode=='intact':
        r.require(all(str(z[k])==x['challenge_'+k] for k in ('ticks','births')) and
                  str(z['active'])==x['active'] and row['sha256']==x['normal_sha256'] and
                  row['prior']==x['normal_prior_sha256'], 'original challenge')
    return z


def one(exe, work, x, levels):
    initial = {k:x[k] for k in ('block','seed','field','entry_active')}
    layout = [(p,m) for p in levels for m in MODES]
    def row(p,m,bad,v,sha='',hist=''):
        y=dict(**initial,level=p,mode=m,hazards=bad,**dict(zip(COUNTS,v,strict=True)),sha256=sha,prior=hist)
        validate(x,y,p,m)
        return y
    if not int(x['entry_active']):
        return [row(p,m,hazard_counts(x['field'])[p],[0]*len(COUNTS)) for p,m in layout]
    dst=work/x['seed']
    dst.mkdir()
    with tempfile.TemporaryDirectory(dir=dst) as name, (dst/'stderr').open('xb') as err:
        root=Path(name)
        raw=subprocess.check_output([exe,root,x['seed'],x['field'],*map(str,levels)],stderr=err,timeout=2400)
        (dst/'raw').write_bytes(raw)
        for k in ('prefix','entry','entry.prior'):
            r.require(r.digest(root/k)==x[k.replace('.','_')+'_sha256'],'replayed development')
        rows=[]
        for (p,m),line in zip(layout,raw.decode('ascii').splitlines(),strict=True):
            level,code,bad,*v=map(int,line.split())
            r.require((level,code)==(p,MODES.index(m)), 'native order')
            key=root/f'{p}-{code}'
            rows.append(row(p,m,bad,v,r.digest(key),r.digest(key.with_suffix('.prior'))))
        return rows


def subset(starts):
    out=[]
    for block in PANELS['calibration']:
        live=[x for x in starts if x['block']==block and int(x['entry_active'])]
        r.require(len(live)>=2, 'verification coverage')
        out.extend((live[0],live[-1]))
    return out


def summarize(starts, levels, rows):
    order = [(x,p,m) for x in starts for p in levels for m in MODES]
    by={(p,m):{} for p in levels for m in MODES}
    for (x,p,m),row in zip(order,rows,strict=True):
        by[p,m][int(x['seed'])]=validate(x,row,p,m)
    n=audit.bits(starts,'entry_active')
    out={}
    for p in levels:
        totals={}
        ends={}
        for m in MODES:
            values=by[p,m]
            ends[m]={s:int(z['active']>0) for s,z in values.items()}
            alive=sum(ends[m].values())
            totals[m]=dict(alive=alive,conditional=describe.interval(alive,n),
                           early={k:sum(z[k]>0 for z in values.values()) for k in ('at512','at2400')},
                           totals={k:sum(z[k] for z in values.values()) for k in COUNTS})
        report=measure(ends['intact'],ends['latest'])
        family=1 if len(levels)<len(LEVELS) and p==min(levels) else None
        contrast=r.assist.contrast(ends['intact'],ends['latest'],family,False)
        r.require(contrast['wins']==report['fn'] and contrast['losses']==report['fp'],'investigator')
        out[str(p)]=dict(**totals,investigator=report,intact_minus_latest=contrast)
    choice=choose({p:out[str(p)]['intact']['alive'] for p in levels},n) if len(levels)==len(LEVELS) else min(levels)
    alive=out[str(choice)]['intact']['alive']
    return dict(assigned=len(starts),entrants=n,levels=out,selected=choice,in_range=n<=5*alive<=4*n,
                blind_control=min((int(x['seed']) for x in starts),key=lambda s:blind(dict(seed=s))))


def check(source, work, panel, prior=None):
    hashes,starts=parents(source,panel)
    levels=grid(panel,prior)
    receipt=r.assist.load(work/'receipt.json')
    r.require(receipt['parent']==hashes and receipt['design']==r.digest(DESIGN)
              and receipt['panel']==panel and receipt['results']==r.digest(work/'copies.csv') and
              receipt['selection']==(prior['selected'] if prior else None),
              'panel provenance')
    rows=audit.rows(work/'copies.csv')
    if panel=='calibration':
        keep={x['seed'] for x in subset(starts)}
        body=[x for x in rows if x['seed'] in keep]
        r.require(r.digest(work/'replay.csv')==receipt['alternate'] and
                  receipt['main']['binary']!=receipt['alt']['binary'] and
                  audit.rows(work/'replay.csv')==body, 'alternate replay')
    return summarize(starts,levels,rows)


def run(source, work, panel, jobs, prior=None):
    hashes,starts=parents(source,panel)
    levels=grid(panel,prior)
    r.require(not work.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    receipt=dict(panel=panel,jobs=jobs,parent=hashes,selection=prior['selected'] if prior else None,
                 design=r.digest(DESIGN),driver=r.digest(Path(__file__)))
    for mode in (('main','alt') if panel=='calibration' else ('main',)):
        dst=work/mode
        t0=time.monotonic()
        exe=r.build(dst,mode,'gradient.cpp')
        t1=time.monotonic()
        subjects=starts if mode=='main' else subset(starts)
        rows=[]
        with ThreadPoolExecutor(jobs) as pool:
            for i,group in enumerate(pool.map(lambda x:one(exe,dst,x,levels),subjects),1):
                rows.extend(group)
                if i%16==0 or i==len(subjects):
                    print(mode,i,round(time.monotonic()-t1,1),flush=True)
        path=work/('copies.csv' if mode=='main' else 'replay.csv')
        r.table(path,rows)
        receipt[mode]=dict(sources=r.digest(exe.with_suffix('.sources')),binary=r.digest(exe),
                           build_seconds=t1-t0,elapsed=time.monotonic()-t1)
        receipt['results' if mode=='main' else 'alternate']=r.digest(path)
    r.emit(work/'receipt.json',receipt)
    r.emit(work/'audit.json',check(source,work,panel,prior))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('work',type=Path)
    cli.add_argument('panel',choices=PANELS)
    cli.add_argument('--jobs',type=int,choices=range(1,10),default=2)
    cli.add_argument('--audit',action='store_true')
    a=cli.parse_args()
    src,root=a.source.resolve(),a.work.resolve()
    prior=check(src,root/'calibration','calibration') if a.panel=='check' else None
    if not a.audit:
        run(src,root/a.panel,a.panel,a.jobs,prior)
    value=check(src,root/a.panel,a.panel,prior)
    r.require(value==r.assist.load(root/a.panel/'audit.json'),'audit drift')
    print(json.dumps(value,sort_keys=True))
