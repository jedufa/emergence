"""Intervene on timing after endogenous evolution with signed intake."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys
import json
import tempfile
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.feedback import run as s
from examples.research.duet.experience.duplication.relative import analyze as a
check=s.require
read=s.source.read
PHASES=(0,2,3,4)
LAGS=(2,3,4)
MEASURES=s.source.old.MEASURES


def customize(cu,level,directory,alternate):
    s.driver.customize(cu,level,directory,alternate)
    rep=s.driver.old.opening.replace
    f=directory.parent/'growth/field.hpp'
    text=rep(f,f.read_text(),'aux_back(cut==2 && i==2 ? 1 : std::min(i,keep))',
         'aux_back(cut>=3 && age>=4 && i==2 ? cut : cut==2 && i==2 ? 1 : std::min(i,keep))')
    f.write_text(text)
    f=directory.parent/'duplication/feedback/experiment.cpp'
    text=rep(f,'#include <fstream>\n'+f.read_text(),'void branch(const Arena& source',
             '#include "timing/schedule.hpp"\nvoid branch(const Arena& source')
    text=rep(f,text,'    save_state(*z,path+".entry");','''    save_state(*z,path+".entry");
    assert(law==3 && !control && c.active);
    schedule(*z,w,seed,path);''')
    f.write_text(text)


def selected(folder):
    if (folder/'panel.csv').is_file():
        rows=read(folder/'panel.csv')
    else:
        rows=(json.loads((folder/'results'/f'{k}-3.json').read_text()) for k in s.ORIGINS)
    result=[]
    for row in rows:
        if row['arm']=='intake' and int(row['active']):
            result.append(row)
        if len(result)==8:
            return result
    raise ValueError('missing selected origins')


def trial(exe,row):
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'frame'
        actual=s.one(exe,int(row['seed']),3,keep=path)
        check(actual==row,'original control drift')
        data=read(Path(str(path)+'.timing'))
        for x in data:
            base=str(path)+'.timing.'+x['phase']+'.'+x['lag']
            for suffix in ('','.inputs'):
                x['inputs_sha256' if suffix else 'sha256']=sha256(Path(base+suffix).read_bytes()).hexdigest()
        return data


def run(folder,discovery,mode):
    folder.mkdir(exist_ok=True)
    ref=selected(discovery)
    if mode=='alt':
        ref=ref[:2]
    all_rows=[]
    with tempfile.TemporaryDirectory() as work:
        exe=s.driver.old.opening.build(Path(work),mode,s.HERE/'experiment.cpp',customize=customize)
        for row in ref:
            cache=folder/(mode+'-'+row['seed']+'.json')
            if not cache.exists():
                data=trial(exe,row)
                tmp=cache.with_suffix('.tmp')
                tmp.write_text(json.dumps(data)+'\n')
                tmp.replace(cache)
            data=json.loads(cache.read_text())
            all_rows.extend(data)
            print(mode,row['seed'],[x['active'] for x in data],flush=True)
    a.table(folder,mode+'.csv',all_rows)


def verify(folder,discovery,record):
    ref=selected(discovery)
    rows=read(folder/'main.csv')
    check(read(folder/'alt.csv')==rows[:24],'alternate builds')
    check([(x['seed'],int(x['phase']),int(x['lag'])) for x in rows]==[
          (r['seed'],d,k) for r in ref for d in PHASES for k in LAGS],'inventory')
    old={r['seed']:r for r in ref}
    for x in rows:
        if x['phase']==x['lag']=='2':
            check(all(x[k]==old[x['seed']]['normal_'+k] for k in (*MEASURES,'sha256','inputs_sha256')),
                  'factual continuation mismatch')
        def n(k):
            return int(x[k])
        check(0<=n('active')<=512 and 1<=n('ticks')<=14400 and (not n('active') or n('ticks')==14400),
              'timing')
        check(n('ticks')<=n('decisions')<=n('ticks')*512 and
              0<=n('good')+n('bad')<=n('decisions') and 0<=n('altered')<=n('decisions'),'counts')
        check(n('earned')>=n('good') and n('lost')>=n('bad') and
              (x['lag']!='2' or not n('altered')),'intake or control')
        check(a.digest.fullmatch(x['sha256']) and a.digest.fullmatch(x['inputs_sha256']),'digest')
    summary=[]
    for phase in PHASES:
        for lag in LAGS:
            data=[x for x in rows if int(x['phase'])==phase and int(x['lag'])==lag]
            summary.append(dict(phase=phase,lag=lag,starts=len(data),
                survivors=sum(int(x['active'])>0 for x in data),
                ticks=sum(int(x['ticks']) for x in data)))
    check(record or (folder/'summary.csv').is_file(),'summary missing')
    a.table(folder,'summary.csv',summary)
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--discovery',type=Path,default=s.HERE/'data')
    p.add_argument('--mode',choices=('main','alt','both'))
    args=p.parse_args()
    if args.mode:
        for mode in ('main','alt') if args.mode=='both' else (args.mode,):
            run(args.data,args.discovery,mode)
    if args.mode!='main':
        verify(args.data,args.discovery,bool(args.mode))
