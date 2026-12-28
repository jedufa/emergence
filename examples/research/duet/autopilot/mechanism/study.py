"""A bounded search that can isolate outputs outside the original forecast."""
from pathlib import Path
import tempfile, argparse
from concurrent.futures import ThreadPoolExecutor
from prospect.build import ROOT,source_id,sha
from prospect.sim import require,read_data,write_data,encode
from prospect.panel import inputs,fixed_file
from prospect.survey import tabulate
from reliability import Journal
from .worker import HERE,Filtered,compile_exe,check
from . import rules

def study(source,out,index,jobs=3,audit=False):
    rows=inputs(source)
    chosen=rules.select(rows)
    require(0<=index<=999 and 1<=jobs<=16,'bad study parameters')
    fields=[2710000027+99041*(2*index+i) for i in range(2)]
    require(not set(fields).intersection(x['seed'] for x in rows),'overlapping origins')
    contract=dict(source=source_id(),survey=sha((source/'origins.csv').read_bytes()),selected=chosen,fields=fields,
                  rules={f:sha((HERE/f).read_bytes()) for f in ('worker.py','filter.hpp','rules.py','study.py','PLAN.md')},
                  adapter=sha((ROOT/'prospect/sim.py').read_bytes()),journal=sha((ROOT/'reliability/journal.py').read_bytes()))
    raw=out/'records'
    base={s:read_data(source/'data'/f'{s}.z') for s in chosen}
    obs={s:{} for s in chosen}
    workers={}
    names=set()
    keys=[]
    def single(exe,s,tasks):
        item={}
        for name,(field,op,sig) in tasks.items():
            path=raw/f'{s}_{name}.z'
            if not path.exists():
                require(not audit,'missing signal probe')
                if s not in workers:
                    workers[s]=Filtered(exe,s).__enter__()
                    require(workers[s].start==base[s]['start'],'signal control prefix changed')
                record=workers[s].probe(field,(op,sig))
                write_data(path,record)
            record=read_data(path)
            detail=check(record,base[s]['start'],field,(op,sig))
            if name in ('intact','full','all'):
                require(record['branch']==base[s]['branches'][int(name!='intact')],'trajectory control mismatch')
            item[name]=dict(**detail,sha256=sha(encode(record)))
        return item
    with Journal(out/'journal',contract,20*len(chosen),readonly=audit) as db, tempfile.TemporaryDirectory() as work:
        exe=Path(work)/'filtered'
        if not audit and chosen and not (out/'report.json').exists():
            raw.mkdir(parents=True,exist_ok=True)
            print('driver',compile_exe(exe),flush=True)
        def step(key,requests,why):
            requests={s:t for s,t in requests.items() if t}
            if not requests: return
            pairs=[(s,k) for s,t in requests.items() for k in t]
            require(not set(pairs).intersection(names) and all(len(obs[s])+len(t)<=20 for s,t in requests.items()),'repeat or oversized task')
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
                require(v==single(exe,s,t),'signal observations changed')
                obs[s].update(v)
            keys.append(key)
            print(key,'completed',db.used,'of',len(chosen)*20,flush=True)
        try:
            step('replay',{s:rules.control(s) for s in chosen},'Reproduce both trajectories and check an alternative implementation')
            step('partition',{s:rules.groups(s) for s in chosen},'Separate recognized and other outputs, and test lag four')
            step('isolate',{s:rules.split(s,obs[s]) for s in chosen},'Test the most frequently affected signature of each implicated group')
            step('transfer',{s:rules.repeat(obs[s],fields) for s in chosen},'Repeat with matched controls in separate fields')
            require(db.keys()==keys and not db.pending() and db.used==len(names),'journal coverage')
            require({f'{s}_{n}.z' for s,n in names}=={p.name for p in raw.glob('*.z')},'unexpected signal record')
            review={str(s):rules.report(s,obs[s],fields) for s in chosen}
            result=dict(selected=chosen,eligible=rules.select(rows,len(rows)),executions=db.used,controls=len(chosen)*3,
                        challenge_world_ticks=sum(x['ticks'] for v in obs.values() for x in v.values()),
                        challenge_agent_decisions=sum(x['decisions'] for v in obs.values() for x in v.values()),
                        review=review)
            fixed_file(out/'report.json',encode(result)+b'\n',audit)
            if chosen:
                table=[dict(origin=s,probe=k,**{field:data[field] for field in sorted(data) if field!='interactions'})
                       for s in chosen for k,data in sorted(obs[s].items())]
                fixed_file(out/'probes.csv',tabulate(table),audit)
            print('finished',len(chosen),'origins',db.used,'probes;',sum('other' in x['probes'] for x in review.values()),'outside the original classes',flush=True)
            return result
        finally:
            for w in workers.values(): w.close()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--index',type=int,required=True)
    cli.add_argument('--jobs',type=int,default=3)
    cli.add_argument('--audit',action='store_true')
    a=cli.parse_args()
    study(a.source,a.out,a.index,a.jobs,a.audit)
