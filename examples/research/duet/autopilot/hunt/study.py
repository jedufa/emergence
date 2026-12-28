"""Run a bounded event investigation. No selected agent, time or rule is accepted from a model."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import tempfile,zlib
from prospect.build import ROOT,sha
from prospect.panel import inputs,fixed_file
from prospect.sim import require,encode,read_data,write_data
from reliability import Journal
from witness.worker import source_id,Witness,verify,compile_exe
from . import policy as P

def compare(factual,obs,event,original=None):
    """Match the prefix, operation and the local accounting before interpreting descendants."""
    t=event['tick']
    require(set(obs)==set(P.ROLES),'missing operation')
    for key,r in obs.items():
        require(r['frames'][:t]==factual['frames'][:t],'event prehistory changed')
        base=factual['frames'][t]
        current=r['frames'][t]
        dropped=int(key in ('cancel','reserve'))
        require(base['living']<512 and
                current['living']==base['living']-dropped and
                current['births']==base['births']-dropped and
                current['energy']==base['energy'] and
                current['deaths']==base['deaths'] and
                current['rich']==base['rich']+dropped*sum(60<=event[parent]<75 for parent in ('energy_a','energy_b')),
                'intervention accounting mismatch')
        if original is not None:
            require(r['frames'][:t+1]==original[key]['frames'][:t+1],'suffix changed event')
    if original is None:
        for column in ('frames','branch'):
            require(obs['sham'][column]==factual[column],'sham drift')
    require(obs['reserve']['receipt']['next_id']==obs['sham']['receipt']['next_id'],'next ID drift')

def study(source,out,index,audit=False,limit=P.LIMIT):
    require(type(index) is int and 0<=index<=999,'field block')
    rows=inputs(source)
    chosen=P.select(rows,limit)
    suffixes=[3400000247+65537*(index*4+i) for i in range(4)]
    require(not set(suffixes).intersection(x['seed'] for x in rows),'overlapping key')
    contract=dict(engine=source_id(),survey=sha((source/'origins.csv').read_bytes()),selected=chosen,limit=limit,
        rules={p:sha((ROOT/p).read_bytes()) for p in ('hunt/policy.py','hunt/study.py','hunt/PLAN.md',
        'prospect/sim.py','prospect/panel.py','prospect/survey.py','reliability/journal.py')},suffixes=suffixes)
    raw=out/'records'
    if not audit: raw.mkdir(parents=True,exist_ok=True)
    names=set()
    keys=[]
    counters=dict(challenge_world_ticks=0,challenge_agent_decisions=0)
    cases={}
    with Journal(out/'journal',contract,P.COST*len(chosen),readonly=audit) as db,tempfile.TemporaryDirectory() as work:
        previous=set(db.keys()) | set(db.pending())
        require(all(p.stem.rsplit('_',1)[0] in previous for p in raw.glob('*.z')),
                'unreserved raw record')
        exe=Path(work)/'worker'
        for seed in chosen:
            base=read_data(source/'data'/f'{seed}.z')
            with ExitStack() as stack:
                workers=[]
                def ask(label,why,event=None,suffix=None,original=None):
                    ident=f'{seed}_{label}'
                    require(ident not in keys,'duplicate bundle')
                    roles=P.ROLES if event is not None else ('trace',)
                    def observe(write):
                        full={}; small={}
                        for role in roles:
                            name=ident+'_'+role+'.z'
                            path=raw/name
                            if not path.is_file():
                                require(write and not audit,'missing intervention record')
                                if not workers:
                                    if not exe.exists(): require(compile_exe(exe)==contract['engine'],'worker changed')
                                    w=stack.enter_context(Witness(exe,seed))
                                    require(w.start==base['start'],'source replay drift')
                                    workers.append(w)
                                result=workers[0].measure(seed,0,role,event,suffix,P.UNTIL)
                                write_data(path,result)
                            item=read_data(path)
                            metrics=verify(item,base['start'],seed,0,role,event,suffix,P.UNTIL)
                            full[role]=item
                            small[role]=dict(**metrics,sha256=sha(encode(item)),receipt=item['receipt'])
                            names.add(name)
                        if event is None:
                            require(full['trace']['branch']==base['branches'][0],'trace changed survey result')
                        else:
                            compare(trace,full,event,original)
                        return full,small
                    def collect():
                        try:
                            return observe(True)[1]
                        except (ValueError,zlib.error,KeyError,TypeError):
                            # Only the uncommitted reservation may be quarantined.
                            # Keep diagnostics. Require an explicit restart for another attempt.
                            root=out/'rejected'
                            root.mkdir(exist_ok=True)
                            dump=Path(tempfile.mkdtemp(prefix=ident+'-',dir=root))
                            for role in roles:
                                path=raw/(ident+'_'+role+'.z')
                                if path.is_file(): path.rename(dump/path.name)
                            raise
                    paid=db.run(ident,len(roles),keys[-1:],why+' / '+sha(encode([event,suffix])),
                                collect)
                    full,small=observe(False)
                    require(paid==small,'altered receipt')
                    keys.append(ident)
                    for x in small.values():
                        counters['challenge_world_ticks']+=x['ticks']
                        counters['challenge_agent_decisions']+=x['decisions']
                    return full,{k:v['end'] for k,v in small.items()}
                study_trace,_=ask('trace','Observe all early births and count terminal strand ancestry')
                trace=study_trace['trace']
                events=P.nominate(seed,trace['births'],trace['frames'])
                screen={}; arms={}
                for kind,event in events.items():
                    records,ends=ask(kind,'Test '+kind+' birth with all matched controls',event)
                    arms[kind]=records
                    screen[kind]=ends
                focal=P.follow(screen)
                extra={}
                if focal:
                    for field in suffixes:
                        event=events[focal]
                        records,ends=ask(focal+'_'+str(field),'Test survival dependence on later food',event,field,arms[focal])
                        extra[str(field)]=ends
                decisions={k:P.interpret(v,list(extra.values()) if k==focal else []) for k,v in screen.items()}
                cases[str(seed)]=dict(births_logged=len(trace['births']),eligible_births=sum(
                    trace['frames'][b['tick']]['living']<512 for b in trace['births']),
                    selected=events,ends=screen,suffix_target=focal,suffix_ends=extra,results=decisions)
        require(not db.pending() and db.keys()==keys and db.used==len(names),'incomplete study')
        require(names=={p.name for p in raw.glob('*.z')},'raw coverage')
        report=dict(selected=chosen,eligible=[x['seed'] for x in rows if x['end']],
                    review=cases,executions=db.used,reserved=P.COST*len(chosen),**counters)
        fixed_file(out/'report.json',encode(report)+b'\n',audit)
        return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--index',type=int,required=True)
    p.add_argument('--limit',type=int,default=P.LIMIT)
    p.add_argument('--audit',action='store_true')
    a=p.parse_args()
    x=study(a.source,a.out,a.index,a.audit,a.limit)
    print(x['selected'],x['executions'],'executions',x['challenge_world_ticks'],'world ticks')
