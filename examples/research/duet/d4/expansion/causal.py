"""Audit replicated interventions across every eligible expansion origin."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import time

from .. import audit, campaign, functional, run as r
from ..replication import contrast as c
from . import ledger

FLAGS = {'narrow':'all','wide':'wide'}
FILES = ('cases.csv','development.csv','census.csv')


def select(parent, name, kind):
    if name in campaign.BLOCKS:
        root = parent/name
        counts = ledger.check(root,name)
        src,roots = functional.inputs(root,name)
        eligible = {x['seed']:x for x in counts if x['phase']=='entry'
                    and x['arm']=='rotating_scattered'}
        r.require(list(eligible)==[x['seed'] for x in roots], 'entry join')
        selected = [x for x in roots if int(eligible[x['seed']][kind])]
    else:
        # Exploratory wider scan includes *every* entrant in the two old
        # panels. The original prediction remains a separate frozen test.
        r.require(name in ('discovery','replication') and kind=='wide','cohort')
        src,roots = functional.inputs(parent/name/'structure',name)
        selected = [x for x in roots if int(x['entry_active'])]
    return src, roots, selected


def save(folder, results, info):
    folder.mkdir(parents=True)
    rows = {k:[] for k in FILES}
    for phases,branches,counts in results:
        rows['cases.csv'].extend(branches)
        rows['development.csv'].extend(phases)
        rows['census.csv'].append(counts)
    # Explicit empty strata stay visible. A zero-count experiment has
    # a receipt and no native case files.
    for k,data in rows.items():
        if data:
            r.table(folder/k,data)
            info[k]=r.digest(folder/k)
    r.emit(folder/'receipt.json',info)


def verify(parent, name, kind, folder):
    src,roots,selected = select(parent,name,kind)
    info = r.assist.load(folder/'receipt.json')
    r.require((info['name'],info['kind'],info['parent'])==(name,kind,r.digest(src))
              and info['design']==r.digest(r.HERE/'expansion/GENERALIZE.md')
              and info['protocol']==r.digest(c.DESIGN)
              and info['selected']==[x['seed'] for x in selected]
              and info['mode'] in ('main','alt')
              and all(re.fullmatch('[0-9a-f]{64}',info[k]) for k in ('driver','sources','binary')),
              'causal provenance')
    for k in FILES:
        if selected:
            r.require(r.digest(folder/k)==info[k], 'causal digest')
        else:
            r.require(k not in info and not (folder/k).exists(), 'unexpected case')
    rows = audit.rows(folder/'cases.csv') if selected else []
    census = audit.rows(folder/'census.csv') if selected else []
    phases = audit.rows(folder/'development.csv') if selected else []
    observed,counts = c.validate_cases(selected, rows)
    keep, strict, harm, rescue = [], [], [], []
    r.require(len(phases)==25*len(selected),'development coverage')
    for i,(x,entry) in enumerate(zip(selected,census,strict=True)):
        seed = x['seed']
        trace = phases[25*i:25*(i+1)]
        for t,y in zip(range(0,57601,2400),trace,strict=True):
            r.require(y['seed']==seed and int(y['tick'])==t and 0<=int(y['directional'])<=
                      int(y['subtract'])<=int(y['nonempty'])<=int(y['active'])<=512, 'development')
        r.require(entry['seed']==seed and entry['alive']==x['entry_active']==trace[-1]['active']
                  and entry[kind]==trace[-1]['directional'] and int(entry['narrow'])<=int(entry['wide'])
                  and trace[0]['nonempty']=='0', 'development join')
        if not int(entry[kind]):
            continue
        keep.append(seed)
        if c.hit(observed,seed):
            strict.append(seed)
        for s in (0,1):
            intact = bool(observed[seed,s,'replay']['active'])
            silent = bool(observed[seed,s,'silent_row']['active'])
            if intact and not silent:
                harm.append([seed,s])
            elif silent and not intact:
                rescue.append([seed,s])
    if name in campaign.BLOCKS:
        r.require(keep==info['selected'], 'all eligible entrants')
        independent = [x for x in audit.rows(parent/name/'circuits.csv')
                       if x['phase']=='entry' and x['arm']=='rotating_scattered' and int(x[kind])]
        r.require(census==independent, 'intervention and population census disagree')
    return dict(assigned=len(roots), entrants=audit.bits(roots,'entry_active'),
                analyzed=len(selected),carriers=keep,hits=strict,loss=harm,rescue=rescue,placements=counts)


def execute(exe, parent, out, name, kind, mode, jobs):
    src,roots,selected = select(parent,name,kind)
    start = time.monotonic()
    work = out/name/kind
    work.mkdir(parents=True)
    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(lambda x:c.replay(exe,work,x,FLAGS[kind]),selected))
    info = dict(name=name,kind=kind,mode=mode,driver=r.digest(Path(__file__)),
                protocol=r.digest(c.DESIGN),design=r.digest(r.HERE/'expansion/GENERALIZE.md'),
                sources=r.digest(exe.with_suffix('.sources')),binary=r.digest(exe),
                parent=r.digest(src),selected=[x['seed'] for x in selected],
                elapsed=time.monotonic()-start)
    save(work/'evidence',results,info)
    summary = verify(parent,name,kind,work/'evidence')
    r.emit(work/'evidence/audit.json',summary)
    print(name,kind,len(selected),len(summary['hits']),round(info['elapsed'],2),flush=True)


def run(parent,out,names,jobs,mode):
    r.require(not out.is_relative_to(r.REPO),'external workspace required')
    out.mkdir(parents=True)
    exe = r.build(out,mode,'comparator.cpp')
    for name in names:
        for kind in (FLAGS if name in campaign.BLOCKS else ['wide']):
            execute(exe,parent,out,name,kind,mode,jobs)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('cohorts',nargs='+',choices=(*campaign.BLOCKS,'discovery','replication'))
    cli.add_argument('--mode',choices=('main','alt'), default='main')
    cli.add_argument('--jobs',type=int,choices=range(1,10),default=6)
    a = cli.parse_args()
    run(a.parent.resolve(),a.output.resolve(),a.cohorts,a.jobs,a.mode)
