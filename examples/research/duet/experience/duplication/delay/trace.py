"""Trace the preregistered exploratory example, then decode its strands independently."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.delay import run

a,build=run.a,run.build
check=a.check


def choose(rows):
    group=[r for r in rows if r['idx']>=12 and r['arm']=='delay']
    for test in (lambda r:r['normal_active'] and not r['flat_active'],
                 lambda r:r['normal_active'] and r['late_timing'],
                 lambda r:r['both'],lambda r:r['timing']):
        for r in group:
            if test(r):
                return r


def customize(cu,level,directory,alternate):
    build.customize(cu,level,directory,alternate)
    def patch(path, before, after):
        path.write_text(build.opening.replace(path,path.read_text(),before,after))
    patch(cu,'__device__ int controller_action(',
          'int native_score[7]{};\n__device__ int controller_action(')
    old='        if (action == 5) score += gather_offset;'
    patch(cu,old,old+'\n        native_score[action]=score;')
    src=directory.parent/'duplication/delay/study.cpp'
    patch(src,'#include "replay.hpp"','#include "replay.hpp"\n#include "capture.hpp"')
    patch(src,'    extra::law=law;', '''    selected.open(std::getenv("DUET_CHOICE_RECORD"));
    assert(selected);
    extra::law=law;''')
    patch(src,'        both+=a && b;', '''        both+=a && b;
        if (b) capture(z,j,sites,key,clock[j],action,a,frozen);''')


def obtain(row,folder,mode):
    if not row:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        exe=build.opening.build(Path(tmp),mode,HERE/'study.cpp',customize=customize)
        dest=Path(tmp)/'decisions.jsonl'
        os.environ['DUET_CHOICE_RECORD']=str(dest)
        new=run.execute(exe,tuple(row[k] for k in a.IDS),folder)
        check(new==row,'history changed under capture')
        return [json.loads(v) for v in dest.read_text().splitlines()]


def sign(x):
    return int(x>0)-int(x<0)


def decode(record,energy_only):
    r=record
    offsets=[i*(i+9) for i in range(7)]
    for tag in ('A','B'):
        check(len(r[tag])==len(r['D'+tag]) in offsets,'strand length')
        check(all(-3<=v<=3 for v in r[tag]) and all(0<=v<=2 for v in r['D'+tag]),'bounds')
    n=offsets.index(max(len(r['A']),len(r['B'])))
    def raw(site):
        return sum(r[tag][site] for tag in ('A','B') if site<len(r[tag]))
    lags={}
    def connection(site):
        weight=sign(raw(site))
        delay=max([r['D'+tag][site] for tag in ('A','B')
                   if site<len(r[tag]) and weight and sign(r[tag][site])==weight] or [0])
        if delay:
            lags[site]=delay
        return weight
    sensor=[(connection(o),0 if energy_only else connection(o+1)) for o in offsets[:n]]
    links=[[connection(offsets[i]+9+2*j) for j in range(i)] for i in range(n)]
    motors=[[raw(o+2+k) for k in range(7)] for o in offsets[:n]]
    check(len(r['native'])==7 and len(r['energy'])==len(r['harvest'])==min(18,r['age']),'dimensions')

    def compute(cut=False,flatten=()):
        enabled={k:v for k,v in lags.items() if k not in flatten}
        history=[]
        food=list(r['harvest'])
        balance=list(r['energy'])
        if cut and energy_only and len(balance)>=4:
            balance[-4]=balance[-1]
        if cut and not energy_only and len(food)>=3:
            food[-3]=food[-1]
        for t in range(len(food)):
            def read(seq,k):
                p=t-enabled.get(k,0)
                return seq[p] if p>=0 else 0
            values=[]
            for i,(u,v) in enumerate(sensor):
                o=offsets[i]
                x=u*read(balance,o)+v*read(food,o+1)
                for j,weight in enumerate(links[i]):
                    earlier=t-1-enabled.get(o+9+2*j,0)
                    if earlier>=0:
                        x+=weight*history[earlier][j]
                values.append(max(-1023,min(1023,x)))
            history.append(values)
        hidden=history[-1]
        votes=[r['gain']*sum(sign(x)*motors[i][k] for i,x in enumerate(hidden)) for k in range(7)]
        scores=[x+y for x,y in zip(r['native'],votes,strict=True)]
        return dict(states=hidden,votes=votes,scores=scores,choice=scores.index(max(scores)))

    def label(site):
        i=max(i for i,o in enumerate(offsets) if o<=site)
        delta=site-offsets[i]
        src=('energy','harvest')[delta] if delta<2 else f'row {(delta-9)//2+1}'
        return f'{src} to row {i+1}'
    cases={'factual':compute(),'cut':compute(True),'flat':compute(flatten=lags)}
    for kind,case in cases.items():
        prefix='' if kind=='factual' else kind+'_'
        for name in ('states','votes','choice'):
            check(case[name]==r[prefix+name],'independent reconstruction '+kind+' '+name)
    check(r['choice']!=r['flat_choice'] and lags,'timing did not change winner')
    singles=[dict(address=k,delay=d,connection=label(k),**compute(flatten=[k])) for k,d in sorted(lags.items())]
    return dict(agent=r['agent'],decision=r['tick']+1,rows=n,sensor=sensor,links=links,motors=motors,
                individual=singles,**cases)


def report(folder,mode=None,energy_only=False):
    if energy_only:
        # Permit a replay immediately after the complete pilot is sealed.
        rows=(a.validate(folder) if (folder/'alt.csv').exists() else a.read(folder/'pilot.csv'))
        row,=[r for r in rows if r['seed']==1647111814 and r['sensor']=='energy'
              and r['period']==3 and r['arm']=='delay']
    else:
        row=choose(a.validate(folder))
    prefix='energy-' if energy_only else ''
    path=folder/(prefix+'decisions.json')
    if mode:
        cases=obtain(row,folder,mode)
        run.save(path,(json.dumps({'seed':row and row['seed'],'records':cases},indent=2)+'\n').encode())
    data=json.loads(path.read_text())
    check(data['seed']==(row and row['seed']),'selection')
    records=data['records']
    check(row or not records,'unexpected witness')
    if row:
        for late in (False,True):
            subset=[r for r in records if (r['tick']>=57600)==late]
            check(bool(subset)==bool(row['late_timing' if late else 'timing']),'timing availability')
            check(len(subset)<=2,'extra witness')
            joint=[r['choice']!=r['cut_choice'] for r in subset]
            if not late:
                check(any(joint)==bool(row['both']),'joint availability')
            if len(subset)==2:
                check(joint==[False,True],'unexpected ordering')
    for r in records:
        check(r['tick']%19==7 and (50400<=r['tick']<57600 or 68400<=r['tick']<72000)
              and 0<=r['slot']<512,'sampling')
    proofs=[decode(r,energy_only) for r in records]
    target=folder/(prefix+'scores.json')
    text=json.dumps(proofs,indent=2)+'\n'
    if mode:
        run.save(target,text.encode())
    check(text==target.read_text(),'scores changed')
    print('Seed',data['seed'],'decisions checked',len(proofs))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=HERE/'data')
    cli.add_argument('--mode',choices=('main','alt'),help='rerun this history and capture')
    cli.add_argument('--energy',action='store_true',help='selected pilot instead of signed comparison')
    args=cli.parse_args()
    report(args.data,args.mode,args.energy)
