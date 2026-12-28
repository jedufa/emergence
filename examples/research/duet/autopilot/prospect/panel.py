"""Live controller with deferred reference-panel completion and auditable replay."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import argparse, csv, io, json, os, tempfile, time
from .build import build,source_id,sha,ROOT
from .sim import Session,verify_arm,read_data,write_data,brief,require,atomic,encode
from .survey import checked,tabulate,counts
from . import policy as P
from reliability import Journal

def fixed_file(path,raw,audit):
    if path.exists() or audit: require(path.read_bytes()==raw,'derived report differs '+path.name)
    else: atomic(path,raw)

def inputs(folder,full=False):
    plan=json.loads((folder/'plan.json').read_text())
    require(plan['source']==source_id(),'source changed')
    rows=[]
    for i in range(plan['first'],plan['first']+plan['n']):
        seed=plan['start']+i*plan['multiplier']
        d=read_data(folder/'data'/f'{seed}.z')
        rows.append(checked(d,seed))
    require((folder/'origins.csv').read_bytes()==tabulate(rows),'survey table changed')
    require(json.loads((folder/'summary.json').read_text())==counts(rows),'survey counters changed')
    return rows

class Farm:
    """Hold only selected histories. Never advance the source world while issuing challenges."""
    def __init__(self,source,out,exe,jobs,audit):
        self.source,self.out,self.exe,self.jobs,self.audit=source,out,exe,jobs,audit
        self.workers={}
        self.starts={}
        self.rebuilt=[]
        if not audit: out.mkdir(exist_ok=True,parents=True)
    def __enter__(self): return self
    def __exit__(self,*args):
        for w in self.workers.values(): w.close()
    def entry(self,s):
        if s not in self.starts:
            record=read_data(self.source/'data'/f'{s}.z')
            self.starts[s]=record['start']
        return self.starts[s]
    def run(self,s,requests):
        obs=self.entry(s)
        records={}
        for f,m in requests:
            key=f'{s}_{f}_{m}'
            path=self.out/(key+'.z')
            if not path.exists():
                require(not self.audit,'missing raw observations')
                if s not in self.workers:
                    w=Session(self.exe,s).__enter__()
                    self.workers[s]=w
                    require(w.start==obs,'recreated founder history mismatch')
                    self.rebuilt.append(s)
                ans=self.workers[s].branch(f,m)
                write_data(path,ans)
            r=verify_arm(read_data(path),obs,f,m)
            records[key]=dict(**brief(r),digest=sha(encode(r)))
        return records
    def read_batch(self,requests):
        groups={}
        for s,f,m in requests: groups.setdefault(s,[]).append((f,m))
        require(len(set(requests))==len(requests)>0,'duplicate or empty batch')
        with ThreadPoolExecutor(max_workers=self.jobs) as pool:
            batches=list(pool.map(lambda s:self.run(s,groups[s]),groups))
        return {k:v for batch in batches for k,v in batch.items()}

def pair(rows,s,f):
    a,b=[rows[f'{s}_{f}_{m}'] for m in (0,8)]
    return dict(seed=s,field=f,intact=a['end'],restricted=b['end'],ticks=a['ticks']+b['ticks'],
                decisions=a['decisions']+b['decisions'],altered=b['altered'])

def panel(source,out,index,jobs,audit=False,stop=False):
    require(0<=index<=999 and 1<=jobs<=16,'bad panel settings')
    rows=inputs(source)
    chosen=P.select(rows)
    fields=[2480000309+104729*(index*8+i) for i in range(8)]
    require(not set(fields).intersection(x['seed'] for x in rows),'overlapping field and founder key')
    design=dict(fields=fields,source=source_id(),survey=sha((source/'origins.csv').read_bytes()),
                sizes=[16,8,8,96],rules={f:sha((ROOT/f).read_bytes()) for f in ['prospect/policy.py','prospect/panel.py',
                   'prospect/PANEL.md','prospect/sim.py','prospect/survey.py','reliability/journal.py']},
                origins=list(chosen))
    pairs={}
    history={}
    seen=set()
    with Journal(out/'journal',design,len(fields)*len(chosen),readonly=audit) as db, tempfile.TemporaryDirectory() as work:
        exe=Path(work)/'worker'
        if not audit and not (out/'comparison.json').exists(): build(exe)
        with Farm(source,out/'observations',exe,jobs,audit) as farm:
            def ask(key,parents,reason,query):
                require(len(set(query))==len(query) and not set(query)&set(pairs),'repeated pair request')
                requests=[(s,f,m) for s,f in query for m in (0,8)]
                ident=sha(encode(query))
                def collect():
                    print('launch',key,len(query),'matched queries',flush=True)
                    data=farm.read_batch(requests)
                    return dict(query=[list(q) for q in query],observations=data)
                d=db.run(key,len(query),parents,reason+' / '+ident,collect)
                require(d['query']==[list(q) for q in query],'decision drift')
                for s,f,m in requests:
                    k=f'{s}_{f}_{m}'
                    raw=verify_arm(read_data(farm.out/(k+'.z')),farm.entry(s),f,m)
                    require(dict(**brief(raw),digest=sha(encode(raw)))==d['observations'][k],'outcome drift')
                    seen.add(k)
                require(len(requests)==len(d['observations']),'extra observation')
                for s,f in query:
                    v=pair(d['observations'],s,f)
                    pairs[s,f]=v
                    history.setdefault(s,[]).append(v)
                print(key,P.score(chosen,history),flush=True)
            stages=['screen','prioritize','audit-sample']
            reasons=['Give every origin one matched challenge','Check unresolved errors and effects',
                     'Prioritize open issues with two seats for coverage']
            for i,key in enumerate(stages):
                ask(key,stages[:i],reasons[i],P.choose(chosen,fields,history,i))
            snap=P.score(chosen,history)
            flags={str(k):P.find(chosen[k],v) for k,v in history.items()}
            fixed_file(out/'adaptive.json',encode(dict(metrics=snap,decisions=flags))+b'\n',audit)
            if stop: return snap
            rest=[(s,f) for s in chosen for f in fields if (s,f) not in pairs]
            ask('reference',stages,'Check misses after recording adaptive decisions',rest)
            require(not db.pending() and db.remaining==0 and db.keys()==stages+['reference'],'incomplete ledger')
            require({p.stem for p in farm.out.glob('*.z')}==seen,'extra observations')
            scores=P.compare(chosen,fields,pairs)
            require(scores['adaptive']==snap,'offline and live policies diverged')
            fixed_file(out/'comparison.json',encode(scores)+b'\n',audit)
            fixed_file(out/'pairs.csv',tabulate([pairs[k] for k in sorted(pairs)]),audit)
            fixed_file(out/'selected.csv',tabulate(list(chosen.values())),audit)
            print('comparison',scores,flush=True)
            return scores
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--index',type=int,required=True)
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--audit',action='store_true')
    p.add_argument('--stop-after-adaptive',action='store_true')
    a=p.parse_args()
    panel(a.source,a.out,a.index,a.jobs,a.audit,a.stop_after_adaptive)
