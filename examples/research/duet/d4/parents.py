"""Reproductive contributions of the same sampled subjects used in isolated transfer."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median
from struct import unpack_from
import subprocess
from tempfile import TemporaryDirectory
import time

from . import audit, portability, run as r, second_panel as second

RISKS=(384,288)
MODES=('intact','latest')
LIFE='ticks children paid gathers earned lost'.split()
EVENTS='seen altered exposed changed diverged births_up births_down longer shorter'.split()
KEYS='block seed risk mode sample private'.split()


def protocol():
    return {f:r.digest(r.HERE/f) for f in ('parents.md','parents.py','parents.cpp','world.cpp',
                                            'readout.hpp','portability.py','second_panel.py')}


def physical(x,n):
    t=x['ticks']
    r.require(min(x.values())>=0 and n<=t<=512*n and max(x['paid'],x['gathers'],x['children'])<=t
              and x['earned']+x['lost']<=7*x['gathers'],'physical outcome')


def parse(raw,b,x,frame,picks):
    ages=unpack_from('<512H',frame,26816)
    data=iter(raw.splitlines())
    rows=[]
    for risk in RISKS:
        refs={}
        for i,mode in enumerate(MODES):
            totals=Counter()
            for j,u,width in picks:
                row=list(map(int,next(data).split()))
                age=ages[j]
                r.require(row[:5]==[risk,i,j,u,age],'parent allocation')
                y=dict(zip(LIFE,row[5:-3],strict=True))
                physical(y,1)
                seen,changed,first=row[-3:]
                n=y['ticks']
                possible=max(0,n-max(0,2-age)) if width and i else 0
                r.require(age+n<=512 and seen==possible and 0<=changed<=seen,'lifetime exposure')
                if not i:
                    refs[j]=y
                ref=refs[j]
                r.require((first==-1 and ref==y) or
                          (changed and max(0,2-age)<=first<min(n,ref['ticks'])),'decision divergence')
                totals.update(y)
                totals.update(seen=seen,altered=changed,exposed=int(seen>0),changed=int(changed>0),
                              diverged=int(first>=0),births_up=int(ref['children']>y['children']),
                              births_down=int(ref['children']<y['children']),
                              longer=int(ref['ticks']>n),shorter=int(ref['ticks']<n))
            rows.append(dict(block=b,seed=x['seed'],risk=risk,mode=mode,sample=len(picks),
                             private=sum(w>0 for _,_,w in picks),**{k:totals[k] for k in LIFE+EVENTS}))
    r.require(next(data,None) is None,'unassigned treatment')
    return rows


def one(work,b,x,src,key):
    seed=x['seed']
    for name in ('prefix','entry','entry.prior'):
        r.require(r.digest(src/name)==x[name.replace('.','_')+'_sha256'],'native entry')
    frame=(src/'entry').read_bytes()
    _,picks=portability.sample(frame,x)
    state=r.restore(src,int(seed),3,key)
    r.require(sha256(state).hexdigest()==x['state3_sha256'],'parent checkpoint')
    out=work/b/'private'
    raw=None
    for m in ('main','alt'):
        with TemporaryDirectory(dir=out) as name:
            path=Path(name)
            (path/'sample').write_text(''.join(f'{j} {u} {w}\n' for j,u,w in picks))
            with (out/(seed+'.'+m+'.err')).open('xb') as err:
                trace=subprocess.check_output([work/m,path,seed,x['field']],input=state,
                                              stderr=err,timeout=900)
            for k in ('entry','entry.prior','normal','normal.prior'):
                r.require(r.digest(path/k)==x[k.replace('.','_')+'_sha256'],'control drift')
            if raw is None:
                raw=trace
                with (out/seed).open('xb') as f:
                    f.write(raw)
            else:
                r.require(trace==raw,'CPU disagreement')
    return parse(raw,b,x,frame,picks),sha256(raw).digest()


def build(work):
    r.require(not work.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    info={}
    for m in ('main','alt'):
        exe=r.build(work,m,'parents.cpp')
        info[m]=dict(sources=r.digest(exe.with_suffix('.sources')),binary=r.digest(exe))
    r.emit(work/'build.json',dict(info,protocol=protocol()))


def run(root,work,b,study,jobs):
    r.require(not work.is_relative_to(r.REPO) and not study.is_relative_to(r.REPO),'external only')
    info=r.assist.load(work/'build.json')
    r.require(info['protocol']==protocol() and all(
        r.digest(work/m)==info[m]['binary'] and r.digest(work/(m+'.sources'))==info[m]['sources']
        for m in ('main','alt')),'rebuild in a new directory')
    source,keep=second.entrants(root/b,b)
    model=r.assist.load(root/b/'model.json')
    key=tuple(bytes.fromhex(model[k]) for k in ('sources','binary'))
    index={x['seed']:i for i,x in enumerate(audit.rows(root/b/'results.csv'))
           if x['arm']=='rotating_scattered'}
    dst=work/b
    (dst/'private').mkdir(parents=True)
    def single(x):
        src=study/'cases'/f"{index[x['seed']]:06}"/'native'
        return one(work,b,x,src,key)
    start=time.monotonic()
    rows=[]
    h=sha256()
    with ThreadPoolExecutor(jobs) as pool:
        for i,(group,digest) in enumerate(pool.map(single,keep),1):
            rows.extend(group)
            h.update(digest)
            print(b,i,len(keep),round(time.monotonic()-start,1),flush=True)
    if rows:
        r.table(dst/'communities.csv',rows)
    rec=dict(build=info,parent=source,block=b,entrants=len(keep),paired_tapes=h.hexdigest(),
             model=r.digest(root/b/'model.json'),rows=r.digest(dst/'communities.csv') if rows else None)
    r.emit(dst/'receipt.json',rec)
    r.emit(dst/'audit.json',check(root,dst,b))


def check(root,folder,b):
    parent,keep=second.entrants(root/b,b)
    rec=r.assist.load(folder/'receipt.json')
    info=rec['build']
    table=folder/'communities.csv'
    r.require(rec['parent']==parent and rec['block']==b and rec['entrants']==len(keep)
              and rec['model']==r.digest(root/b/'model.json') and info['protocol']==protocol()
              and rec['rows']==(r.digest(table) if keep else None) and bool(keep)==table.is_file()
              and info['main']['binary']!=info['alt']['binary']
              and len(bytes.fromhex(rec['paired_tapes']))==32,'parent provenance')
    data=iter(audit.rows(table) if keep else [])
    panel={}
    totals={str(p):{m:Counter() for m in MODES} for p in RISKS}
    for x in keep:
        seed=x['seed']
        effects={}
        private=None
        for risk in RISKS:
            for m in MODES:
                row=next(data)
                r.require(list(row)==KEYS+LIFE+EVENTS and
                          [row[k] for k in KEYS[:-1]]==[b,seed,str(risk),m,'16'],'sample assignment')
                if private is None:
                    private=int(row['private'])
                y={k:int(row[k]) for k in LIFE+EVENTS}
                physical(y,16)
                r.require(int(row['private'])==private<=16 and
                          max(y['births_up']+y['births_down'],y['longer']+y['shorter'])
                          <=y['diverged']<=y['changed']<=y['exposed']<=private and
                          y['changed']<=y['altered']<=y['seen']<=min(y['ticks'],512*private)
                          and y['exposed']<=y['seen'] and
                          (m!='intact' or not y['seen']),'exposure')
                if m=='intact':
                    ref=y
                else:
                    change=ref['children']-y['children']
                    r.require((y['diverged'] or all(y[k]==ref[k] for k in LIFE))
                              and (not change or y['births_up' if change>0 else 'births_down'])
                              and (ref['ticks']==y['ticks'] or
                                   y['longer' if ref['ticks']>y['ticks'] else 'shorter']),'birth ledger')
                    effects[str(risk)]=change
                totals[str(risk)][m].update(y)
        panel[seed]=effects
    r.require(next(data,None) is None,'unassigned parents')
    return dict(panel=panel,totals=totals)


def verify(root,folder,isolated):
    totals={str(p):{m:Counter() for m in MODES} for p in RISKS}
    panel={}
    energy={}
    for b in second.BLOCKS:
        result=check(root,folder/b,b)
        transfers=second.check(root,isolated/b,b)['panel']
        r.require(result==r.assist.load(folder/b/'audit.json') and
                  panel.keys().isdisjoint(result['panel']) and transfers.keys()==result['panel'].keys(),
                  'matched communities')
        panel.update(result['panel'])
        energy.update({s:v['grouped']['living'] for s,v in transfers.items()})
        for risk,group in result['totals'].items():
            for m,y in group.items():
                totals[risk][m].update(y)

    def comparison(values,adjust):
        v=list(values.values())
        r.require(v,'no entrants')
        out=r.assist.contrast(values,dict.fromkeys(values,0),2 if adjust else None,False)
        out['sign_balance_pp']=out.pop('difference_pp')
        return dict(out,total=sum(v),median=median(v),mean=round(sum(v)/len(v),6))

    contrasts={}
    for p in totals:
        values={s:x[p] for s,x in panel.items()}
        contrasts[p]=comparison(values,p=='384')
        r.require(sum(values.values())==totals[p]['intact']['children']-totals[p]['latest']['children'],
                  'parent summary')
        contrasts[p]['also_energy']=sum(v>0 and energy[s]>0 for s,v in values.items())
    contrasts['interaction']=comparison({s:x['384']-x['288'] for s,x in panel.items()},True)
    return dict(assigned=len(second.BLOCKS)*128,entrants=len(panel),subjects=len(panel)*16,
                energy_gains=sum(v>0 for v in energy.values()),example=panel[second.EXAMPLE],
                contrasts=contrasts,totals=totals)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cmd=cli.add_subparsers(dest='operation',required=True)
    cmd.add_parser('build').add_argument('work',type=Path)
    execute=cmd.add_parser('run')
    execute.add_argument('root',type=Path)
    execute.add_argument('work',type=Path)
    execute.add_argument('block',choices=second.BLOCKS)
    execute.add_argument('study',type=Path)
    execute.add_argument('--jobs',type=int,choices=range(1,10),default=2)
    a=cli.parse_args()
    if a.operation=='build':
        build(a.work.resolve())
    else:
        run(a.root.resolve(),a.work.resolve(),a.block,a.study.resolve(),a.jobs)
