"""State at restoration predicts recovery. A and B have explicitly different roles."""
from pathlib import Path
import tempfile,json,argparse
from concurrent.futures import ThreadPoolExecutor
from prospect.build import ROOT,source_id,sha
from prospect.sim import require,read_data,write_data,encode
from prospect.panel import inputs,fixed_file
from prospect.survey import tabulate
from reliability import Journal
from temporal.policy import select
from .observe import HERE, Meter, compile_exe, verify, TIMES
from .fit import fit,calls,compare

def run(source,out,locked_path=None,jobs=3,audit=False,alt=None,limit=16):
    rows=inputs(source)
    chosen=select(rows,limit)
    train=locked_path is None
    fields=[] if train else ([2870000039,2870104800] if alt is None else list(alt))
    require(len(fields)==len(set(fields)) and not set(fields).intersection(x['seed'] for x in rows),'overlapping field')
    require(1<=jobs<=16 and 1<=limit<=16,'bad job count')
    locked=None if train else json.loads(locked_path.read_text())
    if not train: require(not set(locked['origins']).intersection(x['seed'] for x in rows),'overlapping training data')
    contract=dict(source=source_id(),survey=sha((source/'origins.csv').read_bytes()),selected=chosen,fields=fields,
                  frozen=None if train else sha(encode(locked)),limit=limit,
                  rules={f:sha((HERE/f).read_bytes()) for f in ('observe.py','observations.hpp','run.py','fit.py','PLAN.md')},
                  dependencies={p:sha((ROOT/p).read_bytes()) for p in ['prospect/sim.py','temporal/pulse.hpp',
                                                                       'temporal/worker.py','temporal/policy.py','reliability/journal.py']})
    raw=out/'records'
    base={s:read_data(source/'data'/f'{s}.z') for s in chosen}
    workers={}
    names=set()
    keys=[]
    def single(exe,s,tasks):
        item={}
        for f,t in tasks:
            name=f'{s}_{f}_{t}'
            path=raw/(name+'.z')
            if not path.exists():
                require(not audit,'missing meter record')
                if s not in workers:
                    workers[s]=Meter(exe,s).__enter__()
                    require(workers[s].start==base[s]['start'],'rebuild drift')
                record=workers[s].measure(f,t)
                write_data(path,record)
            record=read_data(path)
            detail=verify(record,base[s]['start'],f,t)
            if f==s:
                if t in (0,14400):
                    require(record['branch']==base[s]['branches'][int(bool(t))],'survey control mismatch')
                elif train and t in (256,512):
                    prior=source.parent.parent/'timing'/source.name/'records'/f'{s}_early{t}.z'
                    require(record['branch']==read_data(prior)['branch'],'previous dose mismatch')
            item[name]=dict(**detail,frames=record['frames'],sha256=sha(encode(record)))
        return item
    budget=7*len(chosen)*(len(fields)+1)
    with Journal(out/'journal',contract,budget,readonly=audit) as db,tempfile.TemporaryDirectory() as work:
        exe=Path(work)/'meter'
        if not audit and chosen and not (out/'report.json').exists():
            raw.mkdir(parents=True,exist_ok=True)
            print('driver',compile_exe(exe),flush=True)
        def step(key,requests,why):
            requests={s:t for s,t in requests.items() if t}
            if not requests: return {}
            identities=[f'{s}_{f}_{t}' for s,tasks in requests.items() for f,t in tasks]
            require(not set(identities).intersection(names) and len(identities)==len(set(identities)),'repeated probe')
            names.update(identities)
            def run_tasks():
                print(key,'running',len(identities),why,flush=True)
                with ThreadPoolExecutor(jobs) as pool:
                    futures=[pool.submit(single,exe,s,t) for s,t in requests.items()]
                    return {name:v for job in futures for name,v in job.result().items()}
            result=db.run(key,len(identities),keys.copy(),why+' / '+sha(encode(identities)),run_tasks)
            require(set(result)==set(identities),'incomplete meter result')
            for s,tasks in requests.items():
                for f,t in tasks: require((raw/f'{s}_{f}_{t}.z').is_file(),'missing measurement')
                for k,v in single(exe,s,tasks).items(): require(v==result[k],'meter result drift')
            keys.append(key)
            print(key,'completed',db.used,'of',budget,flush=True)
            return result
        try:
            controls=step('controls',{s:[(f,t) for f in [s,*fields] for t in (0,14400)] for s in chosen},
                          'Collect forecasts from the sustained-loss history and match original controls')
            table=[]; buy={}; predictions={}
            for s in chosen:
                buy[s]=[]
                for f in [s,*fields]:
                    ok=controls[f'{s}_{f}_0']['end'];bad=controls[f'{s}_{f}_14400']['end']
                    eligible=bool(ok and not bad)
                    table.append(dict(origin=s,field=f,intact=ok,sustained=bad,eligible=eligible))
                    if not eligible: continue
                    measurements=dict(zip(TIMES,controls[f'{s}_{f}_14400']['frames'],strict=True))
                    if locked: predictions[f'{s}_{f}']=calls(measurements,locked['models'])
                    buy[s].extend((f,t) for t in TIMES)
            if locked:
                entry=db.run('predictions',0,keys.copy(),'Freeze before dispatching restoration tests',lambda:predictions)
                require(entry==predictions,'forecast drift')
                keys.append('predictions')
                fixed_file(out/'predictions.json',encode(predictions)+b'\n',audit)
            actual=step('pulses',buy,'Test all durations. Compare prefix censuses before the choices diverge.')
            rows=[]
            for s,requests in buy.items():
                for f,t in requests:
                    outcome=actual[f'{s}_{f}_{t}']
                    original=controls[f'{s}_{f}_14400']
                    j=TIMES.index(t)
                    require(outcome['frames'][:j+1]==original['frames'][:j+1],'pre-restoration mismatch')
                    rows.append(dict(origin=s,field=f,duration=t,**{k:v for k,v in sorted(original['frames'][j].items())},
                                     end=outcome['end'],ticks=outcome['ticks'],decisions=outcome['decisions'],altered=outcome['altered']))
            require(db.keys()==keys and not db.pending() and db.used==len(names),'journal coverage')
            require(names=={p.stem for p in raw.glob('*.z')},'raw meter coverage')
            if train:
                locked=fit(rows)
                fixed_file(out/'rules.json',encode(locked)+b'\n',audit)
            grouped={key:[r for r in rows if (r['field']==r['origin'])==same] for key,same in [('original',True),('additional',False)]}
            report=dict(selected=chosen,eligible=select(inputs(source),100000),training=train,executions=db.used,
                        selected_rule=locked['selected'],reserved=budget,
                        challenge_world_ticks=sum(x['ticks'] for v in (controls,actual) for x in v.values()),
                        challenge_agent_decisions=sum(x['decisions'] for v in (controls,actual) for x in v.values()))
            for key,subset in grouped.items():
                report[key]=dict(by_duration={str(t):[sum(bool(r['end']) for r in subset if r['duration']==t),sum(r['duration']==t for r in subset)] for t in TIMES},
                                 evaluation=compare(subset,locked))
            if rows: fixed_file(out/'responses.csv',tabulate(rows),audit)
            if table: fixed_file(out/'controls.csv',tabulate(table),audit)
            fixed_file(out/'report.json',encode(report)+b'\n',audit)
            print('Finished',len(chosen),'origins',db.used,'probes',report['original']['by_duration'],flush=True)
            return report
        finally:
            for w in workers.values(): w.close()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--locked',type=Path)
    cli.add_argument('--jobs',type=int,default=3)
    cli.add_argument('--audit',action='store_true')
    a=cli.parse_args()
    run(a.source,a.out,a.locked,a.jobs,a.audit)
