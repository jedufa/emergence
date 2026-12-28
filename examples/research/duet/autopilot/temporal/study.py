"""Response-directed timed challenges. Progress and choices are committed before further branching."""
import json, tempfile, argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from prospect.build import ROOT,source_id,sha
from prospect.sim import require,encode,read_data,write_data
from prospect.panel import inputs,fixed_file
from prospect.survey import tabulate
from reliability import Journal
from .worker import Timed,compile_exe,check,HERE
from .policy import CONTROL,CHALLENGE,select,next_time,interpretation

def study(source,out,jobs=3,audit=False,limit=8):
    rows=inputs(source)
    chosen=select(rows,limit)
    require(1<=jobs<=16 and 1<=limit<=16,'bad job count or limit')
    contract=dict(source=source_id(),survey=sha((source/'origins.csv').read_bytes()),selected=chosen,limit=limit,
                  rules={f:sha((HERE/f).read_bytes()) for f in ('worker.py','pulse.hpp','policy.py','study.py','PLAN.md')},
                  adapter=sha((ROOT/'prospect/sim.py').read_bytes()),journal=sha((ROOT/'reliability/journal.py').read_bytes()))
    raw=out/'records'
    base={s:read_data(source/'data'/f'{s}.z') for s in chosen}
    obs={s:{} for s in chosen}
    workers={}
    names=set()
    keys=[]
    def single(exe,s,tasks):
        item={}
        for name,param in tasks.items():
            path=raw/f'{s}_{name}.z'
            if not path.exists():
                require(not audit,'missing time probe')
                if s not in workers:
                    workers[s]=Timed(exe,s).__enter__()
                    require(workers[s].start==base[s]['start'],'timing control prefix changed')
                record=workers[s].probe(s,param)
                write_data(path,record)
            record=read_data(path)
            detail=check(record,base[s]['start'],s,param)
            if name in CONTROL:
                require(record['branch']==base[s]['branches'][int(name!='intact')],'trajectory control mismatch')
            item[name]=dict(**detail,sha256=sha(encode(record)))
        return item
    with Journal(out/'journal',contract,11*len(chosen),readonly=audit) as db, tempfile.TemporaryDirectory() as work:
        exe=Path(work)/'timed'
        if not audit and chosen and not (out/'report.json').exists():
            raw.mkdir(parents=True,exist_ok=True)
            print('driver',compile_exe(exe),flush=True)
        def step(key,requests,why):
            if not requests: return
            pairs=[(s,k) for s,t in requests.items() for k in t]
            require(not set(pairs).intersection(names),'repeat request')
            names.update(pairs)
            def run():
                print(key,'running',len(pairs),why,flush=True)
                with ThreadPoolExecutor(jobs) as pool:
                    jobs_by_seed={s:pool.submit(single,exe,s,t) for s,t in requests.items()}
                    return {str(s):task.result() for s,task in jobs_by_seed.items()}
            labels={str(s):t for s,t in requests.items()}
            result=db.run(key,len(pairs),keys.copy(),why+' / '+sha(encode(labels)),run)
            require(set(result)==set(labels),'origin set')
            for s,t in requests.items():
                v=result[str(s)]
                for name in t: require((raw/f'{s}_{name}.z').is_file(),'missing measurement')
                require(v==single(exe,s,t),'time observations changed')
                obs[s].update(v)
            keys.append(key)
            print(key,'completed',db.used,'of',len(chosen)*11,flush=True)
        try:
            step('controls',{s:CONTROL for s in chosen},'Match survey controls and an independent implementation')
            step('start',{s:CHALLENGE for s in chosen},'Compare opening, delayed and neighboring-lag exposure')
            for i in range(5):
                tasks={}
                for s in chosen:
                    nxt=next_time(obs[s])
                    if nxt: tasks[s]={nxt[0]:nxt[1]}
                if not tasks: break
                step(f'search-{i+1}',tasks,'Follow the observed duration response and probe past a transition')
            require(not any(next_time(x) for x in obs.values()),'incomplete duration search')
            require(db.keys()==keys and not db.pending() and db.used==len(names),'journal coverage')
            require({f'{s}_{n}.z' for s,n in names}=={p.name for p in raw.glob('*.z')},'time record mismatch')
            review={str(s):interpretation(v) for s,v in obs.items()}
            result=dict(selected=chosen,eligible=select(rows,len(rows)),executions=db.used,controls=len(chosen)*3,
                        challenge_world_ticks=sum(x['ticks'] for v in obs.values() for x in v.values()),
                        challenge_agent_decisions=sum(x['decisions'] for v in obs.values() for x in v.values()),
                        review=review)
            fixed_file(out/'report.json',encode(result)+b'\n',audit)
            if chosen:
                table=[dict(origin=s,probe=k,**{field:data[field] for field in sorted(data)})
                       for s in chosen for k,data in sorted(obs[s].items())]
                fixed_file(out/'probes.csv',tabulate(table),audit)
            print('finished',len(chosen),'origins',db.used,'probes;',sum(x['timing_changed'] for x in review.values()),'timing contrasts',flush=True)
            return result
        finally:
            for w in workers.values(): w.close()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--jobs',type=int,default=3)
    cli.add_argument('--audit',action='store_true')
    a=cli.parse_args()
    study(a.source,a.out,a.jobs,a.audit)
