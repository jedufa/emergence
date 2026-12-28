"""One local research mission. Receipts record decisions independently of the workers."""
import fcntl,json,os
from pathlib import Path
from prospect.build import ROOT,sha,source_id
from prospect.sim import require,encode
from prospect.survey import survey,counts
from prospect.panel import fixed_file,panel
from temporal.study import study as timing
from mechanism.study import study as masks
from recovery.run import run as recovery
from reversals.study import run as repeat,prepare
from hunt.study import study as births
from hunt.policy import COST,LIMIT
from .attention import evaluate
from .signals import review

MODEL=ROOT/'release/A/rules.json'
ORDER={
    'survey':(),
    'memory':('fields','masks','timing','recovery','repeat','births'),
    'timing':('recovery','repeat','timing','fields'),
    'events':('births','fields'),
    'coverage':('fields',)}
FOLDERS=dict(fields='panels',masks='masks',timing='timing',recovery='release',
             repeat='retry',births='births',reference='panels')
WHY=dict(fields='Challenge errors and controls under alternate food conditions.',
         masks='Localize sensitivity to recognized and unrecognized impulse responses.',
         timing='Compare timing of disruption and check the neighboring lag.',
         recovery='Freeze release forecasts before testing all five durations.',
         repeat='Repeat observed reversals and keep opposing results.',
         births='Contrast ancestry, low-population events without transmitted copies and a blind draw.',
         reference='Measure missed cases after freezing the adaptive view.')
def identity():
    packages=['prospect','coordinator','mechanism','temporal','recovery','hunt','witness','reversals','reliability']
    paths=sorted(p for k in packages for p in (ROOT/k).glob('*') if p.is_file()
                 and p.suffix in ('.py','.cpp','.hpp') and not p.name.startswith('test_'))
    return sha(encode({str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in paths}))
def spec(first,starts,index,objective,cap,reference):
    require(all(type(x) is int for x in (first,starts,index,cap)) and type(reference) is bool,
            'mission parameters must be integers and a reference flag')
    require(0<=first and 1<=starts<=10000 and first+starts<=100000,'invalid founder block')
    require(0<=index<=999 and objective in ORDER and 0<=cap<=100000,'invalid plan')
    require(not reference or 'fields' in ORDER[objective],'reference requires field study')
    return dict(schema=1,first=first,starts=starts,index=index,objective=objective,extra_cap=cap,
                reference=reference,engine=source_id(),controller=identity(),model=sha(MODEL.read_bytes()) if 'recovery' in ORDER[objective] else None)

def cost(stage,n,entrants,survivors):
    return {'fields':64 if entrants>=16 else 0,'masks':20*min(n,8),'timing':11*min(n,8),
            'recovery':21*min(n,16),'repeat':32*min(n,3),'births':COST*min(survivors,LIMIT),
            'reference':192}[stage]

def admissible(stage,census,remaining,done,training_overlap,repeat_cost=None):
    n=sum(bool(x['end']) and not x['restricted'] for x in census if x['living'])
    entrants=sum(bool(x['living']) for x in census)
    survivors=sum(bool(x['end']) for x in census)
    ceiling=cost(stage,n,entrants,survivors)
    if stage=='repeat' and repeat_cost is not None: ceiling=repeat_cost
    if stage=='fields' and entrants<16: return 0,'fewer than sixteen entrants'
    if stage=='recovery' and training_overlap: return 0,'overlap with model calibration'
    if stage=='repeat' and 'recovery' not in done: return 0,'requires recovery grid'
    if stage=='reference' and 'fields' not in done: return 0,'requires completed screen'
    if not ceiling: return 0,'no eligible contrast'
    if ceiling>remaining: return ceiling,'insufficient budget for intact bundle'
    return ceiling,None

def read(path): return json.loads(path.read_bytes())
def put(path,obj,audit): fixed_file(path,encode(obj)+b'\n',audit)
def run(out,plan,jobs=3,audit=False,until=None):
    out=Path(out)
    require(type(jobs) is int and 1<=jobs<=16,'bad worker count')
    require(spec(*(plan[k] for k in ('first','starts','index','objective','extra_cap','reference')))==plan,
            'source or plan changed')
    stages=list(ORDER[plan['objective']])+(['reference'] if plan['reference'] else [])
    require(until in [None,'survey',*stages],'unavailable stopping point')
    if not audit: out.mkdir(parents=True,exist_ok=True)
    fd=os.open(out,os.O_RDONLY)
    try:
        fcntl.flock(fd,(fcntl.LOCK_SH if audit else fcntl.LOCK_EX)|fcntl.LOCK_NB)
        contract=out/'mission.json'
        if not contract.exists(): require(not any(out.iterdir()),'unrecognized output directory')
        expected={f'{i+1:02d}-{k}.receipt.json' for i,k in enumerate(stages)}
        require({p.name for p in out.glob('*.receipt.json')}<=expected,'unknown receipt')
        put(contract,plan,audit)
        s=out/'samples'/'run'
        rows=survey(s,plan['first'],plan['starts'],jobs,audit)
        require([r['seed'] for r in rows]==[2251000001+15013*i for i in
                range(plan['first'],plan['first']+plan['starts'])],'unexpected survey origins')
        for r in rows:
            require(all((type(r[a]) is int and 0<=r[a]<=512) if r['living'] else r[a] is None
                        for a in ('end','restricted')),'missing or invalid paired endpoint')
        census=counts(rows)
        put(out/'attention.json',evaluate(rows),audit)
        if until=='survey': return census
        remaining=plan['extra_cap']
        done={}; decisions=[]; data={}; idx=plan['index']
        overlap=plan['model'] is not None and bool(set(read(MODEL)['origins']).intersection(x['seed'] for x in rows))
        def location(stage): return out/FOLDERS[stage]/'run'
        for i,k in enumerate(stages):
            exact=None
            if k=='repeat' and 'recovery' in done:
                exact=len(prepare(s,location('recovery'),idx)[0]['schedule'])
            reserve,why=admissible(k,rows,remaining,done,overlap,exact)
            note=dict(stage=k,balance=remaining,reserve=reserve,action='skip' if why else 'run',
                      reason=why or WHY[k],depends_on=list(done))
            put(out/f'{i+1:02d}-{k}.json',note,audit)
            if not why:
                target=location(k)
                if k=='fields':
                    result=panel(s,target,idx,jobs,audit,True)
                    metrics=dict(executions=2*result['pairs'],challenge_world_ticks=result['ticks'],
                                 challenge_agent_decisions=result['decisions'])
                    data[k]=read(target/'adaptive.json')
                elif k=='reference':
                    result=panel(s,target,idx,jobs,audit)
                    a,b=result['full'],result['adaptive']
                    metrics=dict(executions=2*(a['pairs']-b['pairs']),challenge_world_ticks=a['ticks']-b['ticks'],
                                 challenge_agent_decisions=a['decisions']-b['decisions'])
                    data[k]=result
                else:
                    if k=='masks': masks(s,target,idx,jobs,audit)
                    if k=='timing': timing(s,target,jobs,audit)
                    if k=='recovery': recovery(s,target,MODEL,jobs,audit)
                    if k=='repeat': repeat(s,location('recovery'),target,idx,jobs,audit)
                    if k=='births': births(s,target,idx,audit)
                    data[k]=read(target/'report.json')
                    metrics={name:data[k][name] for name in ('executions','challenge_world_ticks','challenge_agent_decisions')}
                require(all(type(x) is int and x>=0 for x in metrics.values()) and 0<metrics['executions']<=reserve,'budget accounting mismatch')
                remaining-=metrics['executions']
                done[k]=metrics
                note=dict(**note,**metrics,report_digest=sha(encode(data[k])))
            put(out/f'{i+1:02d}-{k}.receipt.json',note,audit)
            decisions.append(note)
            if until==k: return note
        record=dict(plan_sha256=sha(encode(plan)),survey=census,extra_branches=plan['extra_cap']-remaining,
                    unspent=remaining,decisions=decisions,**review(rows,data))
        put(out/'inbox.json',record,audit)
        return record
    finally:
        os.close(fd)

def status(out):
    plan=read(out/'mission.json')
    inbox=out/'inbox.json'
    phases=list(ORDER[plan['objective']])+(['reference'] if plan['reference'] else [])
    expected={f'{i+1:02d}-{k}.receipt.json' for i,k in enumerate(phases)}
    present={p.name for p in out.glob('*.receipt.json')}
    require(present<=expected,'unexpected receipt')
    receipts=[read(out/f) for f in sorted(present)]
    s=out/'samples/run'
    ready=all((s/k).is_file() for k in ('plan.json','summary.json','origins.csv'))
    covered={f.name for f in (s/'data').glob('*.z')}=={str(2251000001+15013*i)+'.z'
             for i in range(plan['first'],plan['first']+plan['starts'])}
    for item in receipts:
        if item['action']=='run':
            stage=item['stage']
            file=dict(fields='adaptive.json',reference='comparison.json').get(stage,'report.json')
            ready=ready and (out/FOLDERS[stage]/'run'/file).is_file()
    ready=ready and covered and present==expected and inbox.is_file() and (out/'attention.json').is_file()
    return dict(objective=plan['objective'],starts=plan['starts'],saved=len(list((out/'samples/run/data').glob('*.z'))),
        complete=ready,verified=False,stages=[dict(stage=x['stage'],action=x['action']) for x in receipts],
        pending=[read(p)['stage'] for p in sorted(out.glob('??-*.json')) if not p.name.endswith('.receipt.json')
                 and not p.with_suffix('.receipt.json').exists()],
        extra_cap=plan['extra_cap'],completed_extra=sum(x.get('executions',0) for x in receipts))
