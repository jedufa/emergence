"""One private focal intervention at a time, with public community-level comparisons."""
import argparse
from collections import Counter
import itertools
from pathlib import Path
from struct import unpack_from
import subprocess
import time

from . import audit, functional, run as r
from .expansion import causal, ledger
from .garden_verify import draw, fold
from .subjects_audit import decode

FAMILIES={'discovery':'1141044428','b05':'1169510073','b09':'1175623137'}
MODES={0:'intact',4:'silent_row',2:'row_without_gain',6:'unrelated'}
DESIGN=r.HERE/'focal.md'
KEYS='cohort seed pressure shift trial carriers'.split()
LIFE='ticks children paid moves gathers attacks earned lost gains'.split()
EVENTS='available altered exposed changed diverged lives_up lives_down births_up births_down'.split()
PAIRS=list(itertools.product((384,144),(0,1)))


def inputs(root):
    parents={}
    starts={}
    for tag,seed in FAMILIES.items():
        if tag=='discovery':
            folder=r.HERE/'data/discovery/structure'
            cases=r.HERE/'data/comparator/interventions.csv'
        else:
            folder=root/tag
            cases=folder/'narrow/cases.csv'
            result=causal.verify(root,tag,'narrow',folder/'narrow')
            r.require(seed in result['hits'],'not a strict recurrence')
        src,rows=functional.inputs(folder,tag)
        parents[tag]=[r.digest(src),r.digest(cases)]
        x,=(x for x in rows if x['seed']==seed)
        controls=[y for y in audit.rows(cases) if y['seed']==seed and y['trial']=='replay']
        r.require([y['shift'] for y in controls]==['0','1'] and
                  all(y['ticks']=='14400' and int(y['active']) for y in controls)
                  and x['normal_sha256']==controls[0]['sha256'],'reference')
        starts[tag]=x,controls
    return parents,starts


def selection(frame,seed):
    ids=unpack_from('<512Q',frame,32000)
    ages=unpack_from('<512H',frame,26816)
    def rank(j):
        return fold(draw((int(seed),1),0xd4000050,ids[j],0)),ids[j]
    slots=[j for j,(b,h,_) in decode(frame).items() if ledger.targets(b,len(h))&2]
    selected=sorted(slots,key=rank)[:32]
    r.require(len({ids[j] for j in selected})==32,'sample size')
    return [(j,ids[j],ages[j]) for j in selected]


def parse(folder,tag,seed):
    picks=selection((folder/'entry').read_bytes(),seed)
    data=iter((folder/'raw').read_text().splitlines())
    rows=[]
    for p,s in PAIRS:
        refs={}
        for arm,name in MODES.items():
            totals=Counter()
            for j,u,age in picks:
                row=list(map(int,next(data).split()))
                r.require(row[:6]==[p,s,arm,j,u,age],'focal order')
                x=dict(zip(LIFE,row[6:-3],strict=True))
                available,altered,first=row[-3:]
                n=x['ticks']
                r.require(min(x.values())>=0 and 1<=n<=512-age and x['children']<=n
                          and x['paid']<=n and x['moves']+x['gathers']+x['attacks']<=n and
                          x['gains']<=x['earned']<=7*x['gains']<=7*x['gathers']
                          and x['lost']<=7*(x['gathers']-x['gains']),'lifespan or intake')
                r.require(0<=altered<=available<=n and (arm!=4 or available==n)
                          and (arm!=6 or available in (0,n)) and
                          (arm or (not available and first==-1)),'exposure')
                if not arm:
                    refs[j]=x
                ref=refs[j]
                r.require((x==ref and first==-1) or
                          (altered and 0<=first<min(n,ref['ticks'])),'unexplained divergence')
                totals.update(x)
                totals.update(available=available,altered=altered,exposed=int(available>0),
                              changed=int(altered>0),diverged=int(first>=0),
                              lives_up=int(ref['ticks']>n),lives_down=int(ref['ticks']<n),
                              births_up=int(ref['children']>x['children']),
                              births_down=int(ref['children']<x['children']))
            rows.append(dict(cohort=tag,seed=seed,pressure=p,shift=s,trial=name,
                             carriers=len(picks),**{k:totals[k] for k in LIFE+EVENTS}))
    r.require(next(data,None) is None,'unassigned focal')
    return rows


def check(root,folder):
    parents,_=inputs(root)
    rec=r.assist.load(folder/'receipt.json')
    file=folder/'communities.csv'
    r.require(rec['parents']==parents and rec['design']==r.digest(DESIGN)
              and rec['driver']==r.digest(Path(__file__)) and rec['native']==r.digest(r.HERE/'focal.cpp')
              and rec['main']['tapes']==rec['alt']['tapes'] and rec['main']['binary']!=rec['alt']['binary']
              and set(rec['main']['tapes'])==set(FAMILIES) and rec['rows']==r.digest(file),'provenance')
    data=iter(audit.rows(file))
    report={}
    for p,s in PAIRS:
        for tag,seed in FAMILIES.items():
            for arm,name in MODES.items():
                y=next(data)
                r.require(list(y)==KEYS+LIFE+EVENTS and
                          [y[k] for k in KEYS]==[tag,seed,str(p),str(s),name,'32'],'allocation')
                x={k:int(y[k]) for k in LIFE+EVENTS}
                n=x['ticks']
                r.require(min(x.values())>=0 and 32<=n<=512*32 and
                          x['paid']<=n and x['children']<=n and x['moves']+x['gathers']+x['attacks']<=n
                          and x['gains']<=x['earned']<=7*x['gains']<=7*x['gathers']
                          and x['lost']<=7*(x['gathers']-x['gains']) and
                          x['altered']<=x['available']<=n and
                          max(x['lives_up']+x['lives_down'],x['births_up']+x['births_down'])
                          <=x['diverged']<=x['changed']<=x['exposed']<=32 and
                          x['changed']<=x['altered'] and x['exposed']<=x['available']
                          and (arm!=4 or x['available']==n),'physical ledger')
                if not arm:
                    r.require(not x['available'],'changed reference')
                    ref=x
                r.require(x['diverged'] or all(x[k]==ref[k] for k in LIFE),'unchanged trajectories')
                result=report.setdefault(str(p),{}).setdefault(name,Counter())
                result.update(x)
                result.update(intact_minus_births=ref['children']-x['children'],
                              intact_minus_ticks=ref['ticks']-x['ticks'],
                              more_births=int(ref['children']>x['children']),
                              fewer_births=int(ref['children']<x['children']))
    r.require(next(data,None) is None,'extra trials')
    return report


def run(root,work):
    parents,starts=inputs(root)
    r.require(not work.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    rec=dict(parents=parents,design=r.digest(DESIGN),driver=r.digest(Path(__file__)),
             native=r.digest(r.HERE/'focal.cpp'))
    traces={}
    for mode in ('main','alt'):
        exe=r.build(work,mode,'focal.cpp')
        begin=time.monotonic()
        tapes={}
        for tag,(x,controls) in starts.items():
            folder=work/('primary' if mode=='main' else 'alternate')/tag
            folder.mkdir(parents=True)
            with (folder/'raw').open('xb') as f,(folder/'stderr').open('xb') as err:
                subprocess.run([exe,folder,x['seed'],x['field']],stdout=f,stderr=err,
                               timeout=3600,check=True)
            for name in ('prefix','entry','entry.prior'):
                r.require(r.digest(folder/name)==x[name.replace('.','_')+'_sha256'],'development drift')
            for i,y in enumerate(controls):
                r.require(r.digest(folder/str(i))==y['sha256']
                          and r.digest(folder/f'{i}.prior')==y['prior'],'intact reference')
            rows=parse(folder,tag,x['seed'])
            tapes[tag]=r.digest(folder/'raw')
            r.require(traces.setdefault(tag,rows)==rows,'build disagreement')
            print(mode,tag,round(time.monotonic()-begin,1),flush=True)
        rec[mode]=dict(sources=r.digest(exe.with_suffix('.sources')),
                       binary=r.digest(exe),tapes=tapes)
    rows=[row for i in range(len(PAIRS)) for tag in starts for row in traces[tag][4*i:4*i+4]]
    r.table(work/'communities.csv',rows)
    rec['rows']=r.digest(work/'communities.csv')
    r.emit(work/'receipt.json',rec)
    r.emit(work/'audit.json',check(root,work))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('work',type=Path)
    args=cli.parse_args()
    run(args.source.resolve(),args.work.resolve())
