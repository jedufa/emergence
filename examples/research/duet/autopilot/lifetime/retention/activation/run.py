"""Recompute the expression and timing tables on the archived population."""
import argparse
import csv
import json
from pathlib import Path

from . import decisions, lives, report, witness
from .cohort import HERE, b, check, digest, identify, r


def load(name, folder=HERE):
    strings = {'births','original','mute_choices'}
    with (folder/name).open() as f:
        return [{k:int(v) if k not in strings and v else v for k,v in x.items()}
                for x in csv.DictReader(f)]


def artifacts(meta, members, pivots, delays):
    groups,timing = report.summarize(members,pivots,delays)
    files = {k+'.csv':r.source.table(rows) for k,rows in
             (('members',members),('pivots',pivots),('delays',delays),('timing',timing))}
    summary = dict(seed=r.source.SEED, protocol='duet.retention.activation.v1',
                 plan=digest((HERE/'PLAN.md').read_bytes()), archive=digest(r.source.SOURCE.read_bytes()),
                 native=meta, hashes={k:digest(raw) for k,raw in files.items()}, groups=groups,
                 decisions=sum(x['choices'] for x in members),
                 adjacent_tests=sum(x['edits'] for x in members),
                 original_tests=sum(x['original'] not in ('short','low') for x in members))
    files['summary.json'] = (json.dumps(summary,indent=2,sort_keys=True)+'\n').encode()
    return files


def generate(work):
    cohort = identify()
    meta,born,traces = decisions.read(work,cohort)
    members,pivots,delays = [],[],[]
    for i,trace in traces.items():
        row,checked,adjacent = lives.measure(i,cohort,born,trace)
        members.append(row)
        pivots.extend(checked)
        delays.extend(adjacent)
    files = artifacts(meta,members,pivots,delays)
    files['longest.csv'] = witness.record(delays,traces,born)
    return files


def recount():
    """Recount the committed tables without compiling the native observer."""
    members,pivots,delays = [load(k+'.csv') for k in ('members','pivots','delays')]
    meta = json.loads((HERE/'summary.json').read_bytes())['native']
    data = json.loads(r.source.SOURCE.read_bytes())
    first = data['first_child']
    who = {x['uid']:x for x in members}
    check(len(members)==len(who) and list(who)==sorted(who), 'unique members')
    kids = {i:[] for i in who}
    for c,parents in enumerate(data['donors'],first):
        for code in parents:
            if code//2 in who:
                kids[code//2].append(c)
    for i,x in who.items():
        actual = [tuple(map(int,v.split('@'))) for v in x['births'].split()]
        check(kids[i]==[c for c,t in actual] and (i in data['last'])==bool(x['alive'])
              and x['first_child']==min((t for c,t in actual),default=0), 'pedigree')
    for p in pivots+delays:
        person = who[p['uid']]
        check(p['before']!=p['after'] and min(p['margin'],p['altered_margin'])>0
              and p['carrier']==person['carrier'] and p['tick']==person['birth']+p['choice']
              and p['parent_here']==int(p['choice'] in report.clock(person,False)[1])
              and p['fatal']==int(not person['alive'] and p['choice']==person['choices']),
              'event identity')
    for p in pivots:
        check(0 in (p['before'],p['after']) and p['vote']%96==0 and abs(p['vote'])>=p['margin']+p['altered_margin']
              and (p['before']==0)==(p['vote']>0), 'pivotal rest score')
    for h in delays:
        check(h['choice']-h['edit']-1==h['gap']>=6 and h['reading']!=h['substitute']
              and min(h['reading'],h['substitute'])>0, 'delay clock')
    witness.recount(delays,load('longest.csv'))
    return artifacts(meta,members,pivots,delays)


def compare(files,record=False):
    for name,value in files.items():
        path = HERE/name
        if record:
            with path.open('xb') as f:
                f.write(value)
        check(path.read_bytes()==value, 'drift '+name)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,help='verified native observations for full recomputation')
    cli.add_argument('--record',action='store_true',help='write absent results once')
    args = cli.parse_args()
    check(not args.record or args.work,'missing native captures')
    if args.work:
        compare(generate(args.work),args.record)
    compare(recount())
    print('Verified activation tables')
