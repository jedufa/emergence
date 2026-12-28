"""One fixed investigation for every nominated birth, resumable at complete observations."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from prospect.build import ROOT, sha
from prospect.panel import fixed_file
from prospect.sim import encode, require, read_data, write_data, brief
from prospect.survey import counts, survey
from reliability import Journal
from witness import worker as ancestry
from causal_native import worker
from . import policy as P
from .diagnose import explain
from . import relay


def read(path):
    return json.loads(path.read_bytes())


def publish(path, value, audit=False):
    fixed_file(path, encode(value)+b'\n', audit)


def contract():
    roles = ['hunt/policy.py','prospect/sim.py','prospect/survey.py','prospect/panel.py',
             'reliability/journal.py','inquiry/PROTOCOL.md','inquiry/engine.py',
             'inquiry/policy.py','inquiry/diagnose.py','inquiry/relay.py']
    return dict(ancestry=ancestry.source_id(), instrument=worker.source_id(),
                code={k:sha((ROOT/k).read_bytes()) for k in roles})


def checked_plan(root):
    plan = read(root/'plan.json')
    expected = P.plan(*(plan[k] for k in ('first','starts','index','limit','historical')))
    require(encode(plan)==encode(expected), 'unrecognized study plan')
    return expected


def init(root, plan):
    root.mkdir(exist_ok=True,parents=True)
    require(not any(root.iterdir()), 'use a new folder or resume')
    with (root/'plan.json').open('xb') as f:
        f.write(encode(plan)+b'\n')
        f.flush()
        os.fsync(f.fileno())


def import_survey(source, root, index, limit):
    """Reuse a completed survey without reclassifying the data as prospective."""
    info = read(source/'plan.json')
    plan = P.plan(info['first'],info['n'],index,limit,True)
    with open(os.devnull,'w') as silent,contextlib.redirect_stdout(silent):
        survey(source,plan['first'],plan['starts'],1,True)
    root.mkdir(parents=True,exist_ok=True)
    require(not any(root.iterdir()), 'prior work exists in destination')
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        staged = Path(tmp)/'survey'
        (staged/'data').mkdir(parents=True)
        for k in ('plan.json','origins.csv','summary.json'):
            shutil.copyfile(source/k,staged/k)
        for p in (source/'data').glob('*.z'):
            shutil.copyfile(p,staged/'data'/p.name)
        init(root,plan)
        staged.rename(root/'survey')


def _origin(root, seed, spec, tools, audit):
    """One writer per founder. Receipts commit the raw data before the next decision."""
    home = root/'origins'/str(seed)
    survey_file = root/'survey'/'data'/f'{seed}.z'
    base = read_data(survey_file)
    start = base['start']
    spec = dict(**spec, seed=seed, observation=sha(encode(base)))
    keys = []
    paths = set()
    tally = dict(ticks=0,decisions=0,followups=0)
    cases = []
    with Journal(home/'journal',spec,P.PER_ORIGIN,readonly=audit) as log, contextlib.ExitStack() as stack:
        sessions = {}
        def connect(kind):
            if kind not in sessions:
                require(not audit, 'audit cannot launch a worker')
                klass = ancestry.Witness if kind=='trace' else worker.Worker
                active = stack.enter_context(klass(tools[kind],seed))
                require(active.start==start, 'founder development changed')
                sessions[kind] = active
            return sessions[kind]

        def buy(group='trace', event=None, suffix=None, op='trace', why='Trace early births and terminal ancestry'):
            relative = 'trace.z' if op=='trace' else f'{group}/{suffix or 0}/{op}.z'
            require(relative not in paths, 'duplicate investigation request')
            path = home/relative
            def load_or_measure():
                if not path.exists():
                    require(not audit, 'missing observation')
                    if op=='trace':
                        value = connect('trace').measure(seed,0,until=P.UNTIL)
                    else:
                        value = connect('intervene').measure(seed,op,event,suffix)
                    path.parent.mkdir(exist_ok=True,parents=True)
                    write_data(path,value)
                return read_data(path)
            def validate(item):
                if op=='trace':
                    ancestry.verify(item,start,seed,0,until=P.UNTIL)
                    require(item['branch']==base['branches'][0], 'trace replay drift')
                else:
                    worker.verify(item,start,seed,op,event,suffix)
                    if op=='sham' and suffix is None:
                        require(item['branch']==base['branches'][0], 'sham replay drift')
                return dict(sha256=sha(encode(item)), **brief(item['branch']))
            fresh = []
            def execute():
                value = load_or_measure()
                result = validate(value)
                fresh.append(value)
                return result
            require(not path.exists() or relative in log.keys()+log.pending(), 'unreserved raw observation')
            reason = why+' / '+sha(encode([seed,group,op,event,suffix]))
            paid = log.run(relative,1,keys[-1:],reason,execute)
            if fresh:
                item = fresh[0]
            else:
                item = read_data(path)
                require(encode(validate(item))==encode(paid), 'observation and receipt differ')
            keys.append(relative)
            paths.add(relative)
            for k in ('ticks','decisions'):
                tally[k] += paid[k]
            tally['followups'] += 1
            return item

        trace = buy()
        eligible, targets = P.targets(seed,trace)
        for group,event in targets.items():
            original = {}
            ends = {}
            def run(ops, why):
                for op in ops:
                    value = buy(group,event,None,op,why)
                    original[op] = value
                    ends[op] = brief(value['branch'])['end']
            run(P.SCREEN, 'Check cancellation with and without immediate ID preservation and test ID alone')
            t = event['tick']
            require(original['sham']['frames'][:t+1]==trace['frames'][:t+1],
                    'mismatch between ancestry and event worker')
            relays = dict(sensors=[],matings=[],repeat=[])
            repeats = []
            extra = []
            if P.hit(ends):
                run((*P.CORE[4:],*P.PAY), 'Survival changed. Cross presence with both parent payments')
                run(P.ROUTES, 'Isolate post-birth reproduction and the actions of the child')
                run(P.narrow(ends,original['sham']),
                    'A sustained intervention changed survival. Isolate a recorded single tick')
                relays = relay.schedule(ends,original)
                run(relay.operations(relays), 'Separate energy from a first reading and interrupt newly observed later matings')
                extra = P.probes(ends)
                relays['repeat'] = relay.repetition(relays,ends,(*P.CORE,*extra))
                for suffix in spec['fields']:
                    records = {}
                    for op in (*P.CORE,*extra,*relays['repeat']):
                        val = buy(group,event,suffix,op,'Repeat the core contrast and selected pathways under later food')
                        require(val['frames'][:t+1]==original[op]['frames'][:t+1] and
                                all(val['receipt'][k]==original[op]['receipt'][k]
                                    for k in ('after_a','after_b','next_id')),
                                'field changed the event or an earlier census')
                        records[op] = val
                    worker.compare(records,event)
                    paired = {k:brief(v['branch'])['end'] for k,v in records.items()}
                    repeats.append(dict(field=suffix,ends=paired,match=P.match(ends,paired)))
            changes = worker.compare(original,event)
            case = dict(seed=seed,group=group,event=event,ends=ends,hit=P.hit(ends),
                        stable=P.stable(ends),repeats=repeats,probes=extra,relays=relays,
                        ref=f'origins/{seed}/{group}/0/sham.z')
            case.update(explain(case,original,changes))
            cases.append(case)
        require(not log.pending() and keys==log.keys() and log.used==len(paths), 'journal coverage')
        require({p.relative_to(home).as_posix() for p in home.rglob('*.z')}==paths, 'observation coverage')
        data = dict(seed=seed, logged=len(trace['births']),eligible=eligible,cases=cases,**tally)
        publish(home/'casebook.json',data,audit)
        return data


def summaries(plan, rows, results):
    survey_counts = counts(rows)
    cases = sorted((c for r in results for c in r['cases']), key=P.rank)
    summary = dict(starts=plan['starts'],entrants=survey_counts['entrants'],
                   survivors=survey_counts['survived'],origins=len(results),
                   logged=sum(r['logged'] for r in results),eligible=sum(r['eligible'] for r in results),
                   screened=len(cases),hits=sum(c['hit'] for c in cases),
                   followups=sum(r['followups'] for r in results),
                   ticks=survey_counts['world_ticks']+sum(r['ticks'] for r in results),
                   decisions=survey_counts['agent_decisions']+sum(r['decisions'] for r in results))
    return dict(version=1, historical=plan['historical'],
                label='Historical regression' if plan['historical'] else 'Fresh worlds',
                summary=summary, cases=cases)


def run(root, jobs=4, audit=False, survey_only=False):
    require(type(jobs) is int and 1<=jobs<=16, 'worker count must be between 1 and 16')
    root = Path(root).resolve()
    fd = os.open(root,os.O_RDONLY)
    try:
        fcntl.flock(fd,(fcntl.LOCK_SH if audit else fcntl.LOCK_EX)|fcntl.LOCK_NB)
        plan = checked_plan(root)
        source = contract()
        publish(root/'source.json',source,audit)
        print('Checking survey' if audit else 'Survey phase',file=sys.stderr,flush=True)
        with open(os.devnull,'w') as mute,contextlib.redirect_stdout(mute):
            rows = survey(root/'survey',plan['first'],plan['starts'],jobs,audit)
        if survey_only:
            return dict(paused='survey')
        chosen = P.select(rows,plan['limit'])
        spec = dict(plan=plan, fields=P.fields(plan['index']), source=source,
                    survey=sha((root/'survey/origins.csv').read_bytes()))
        require(not set(spec['fields']).intersection(r['seed'] for r in rows), 'field keys overlap')
        publish(root/'allocation.json',dict(selected=chosen,reserved=P.PER_ORIGIN*len(chosen),
                                            **spec),audit)
        if not audit:
            (root/'origins').mkdir(exist_ok=True)
        results = {}
        with tempfile.TemporaryDirectory() as tmp:
            binaries = {k:Path(tmp)/k for k in ('trace','intervene')}
            if chosen and not audit and any(not (root/'origins'/str(s)/'casebook.json').exists() for s in chosen):
                require(ancestry.compile_exe(binaries['trace'])==source['ancestry'],'ancestry source drift')
                require(worker.compile_exe(binaries['intervene'])==source['instrument'],'test source drift')
            if chosen:
                with ProcessPoolExecutor(max_workers=min(jobs,len(chosen))) as pool:
                    futures = [pool.submit(_origin,root,s,spec,binaries,audit) for s in chosen]
                    try:
                        for f in as_completed(futures):
                            obj = f.result()
                            results[obj['seed']] = obj
                            print('Verified origin bundles',len(results),file=sys.stderr,flush=True)
                    except BaseException:
                        for f in futures:
                            f.cancel()
                        raise
        require(set(results)==set(chosen) and
                {p.name for p in (root/'origins').glob('*')}==set(map(str,chosen)), 'origin membership')
        require(contract()==source, 'source changed during run')
        report = summaries(plan, rows, [results[s] for s in chosen])
        publish(root/'report.json',report,audit)
        from why_check import check
        from why_desk.render import render
        reconciliation = check(root)
        require(reconciliation['summary']==report['summary'], 'independent count mismatch')
        publish(root/'audit.json',reconciliation,audit)
        page = render(report).encode()
        fixed_file(root/'Investigator.html',page,audit)
        receipt = dict(version=1,files={name:sha((root/name).read_bytes()) for name in
                    ('source.json','allocation.json','report.json','audit.json','plan.json','Investigator.html')},
                    survey=spec['survey'],origins={str(s):sha(encode(results[s])) for s in chosen})
        publish(root/'receipt.json',receipt,audit)
        return dict(status='verified',revision=receipt['files']['report.json'],
                    report='Investigator.html',**report['summary'])
    finally:
        os.close(fd)
