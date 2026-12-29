"""Collapse paired one-tick copies, retaining identifiers for pivotal decisions."""
import argparse
from collections import Counter, namedtuple
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

from . import native

n, check, HERE = native.n, native.check, native.HERE
FOCUS = native.old.SEED
ARMS = ('last_six','fifth_rest','silence')
SCORES = 'action margin intake ready alive parent balance births'.split()
EVENT = namedtuple('First', 'uid tick choice width arm six fifth silent '.split() +
                   ['actual_'+v for v in SCORES] + ['altered_'+v for v in SCORES])
TOTAL = namedtuple('Coverage','born acted decisions deaths early copies steps')


def strict(r):
    return min(r.actual_margin,r.altered_margin)>0


def parse(raw, row):
    *lines,last = raw.decode('ascii').splitlines()
    tag,*values = last.split()
    c = TOTAL(*map(int,values))
    check(tag=='T' and c.copies==len(lines) and c.born==int(row['normal_births']) and
          c.steps==int(row['normal_ticks']) and 0<=c.deaths<=c.acted<=c.born and
          c.acted<=c.early<=min(7*c.acted,c.decisions) and
          c.decisions<=int(row['normal_decisions']), 'coverage')
    first = 257 + int(row['births'])
    seen = set()
    birth_times = {}
    events = []
    for line in lines:
        r = EVENT(*map(int,line.split()))
        check(first<=r.uid<first+c.born and r.arm in (0,1,2) and
              (r.uid,r.arm) not in seen and 0<r.width<=128, 'birth or first event')
        seen.add((r.uid,r.arm))
        start = r.tick-r.choice
        check(57600<start<r.tick<=57600+c.steps and
              start==birth_times.setdefault(r.uid,start), 'choice time')
        check(0<=min(r.six,r.fifth,r.silent,r.actual_action) and
              max(r.six,r.fifth,r.silent,r.actual_action)<7 and
              r.altered_action==(r.six,r.fifth,r.silent)[r.arm] and
              r.altered_action!=r.actual_action, 'substitution')
        check(r.choice>7 or r.six==r.actual_action, 'incomplete six')
        check(r.fifth==r.actual_action or
              (r.width>=5 and 0 in (r.fifth,r.actual_action)), 'rest score')
        for side in ('actual','altered'):
            a,m,i,e,alive,parent,balance,births = (getattr(r,side+'_'+k) for k in SCORES)
            check(m>=0 and (not i or a==5) and alive in (0,1) and parent in (0,1)
                  and parent<=births and (not parent or (alive and a==0 and e>=60)),
                  'action or parent')
            check((balance==e-15*parent and balance>0) if alive else balance==-32768,
                  'family settlement')
        events.append(r)
    return c,events


def compare(rows):
    out = {'events':len(rows)}
    for column in ('alive','parent','births','ready','intake'):
        delta = [getattr(r,'actual_'+column)-getattr(r,'altered_'+column) for r in rows]
        out[column] = [sum(x>0 for x in delta),sum(x<0 for x in delta),sum(delta)]
    out['also_changed'] = {name:sum(getattr(r,col)!=r.actual_action for r in rows)
                           for name,col in zip(ARMS,('six','fifth','silent'),strict=True)}
    return out


def describe(rows):
    totals = {}
    for i,arm in enumerate(ARMS):
        all_rows = [r for r in rows if r.arm==i]
        ss = [r for r in all_rows if strict(r)]
        totals[arm] = {'all':compare(all_rows),'strict':compare(ss)}
    return totals


def paired(work,name):
    x,y = [(work/m/name).read_bytes() for m in n.d5.MODES]
    check(x==y, 'build disagreement')
    return x


def crosscheck(records):
    directory = HERE.parent/'activation'
    with (directory/'members.csv').open() as f:
        selected = {int(r['uid']):r for r in csv.DictReader(f)}
    with (directory/'pivots.csv').open() as f:
        pivots = {(int(r['uid']),int(r['choice'])):r for r in csv.DictReader(f)}
    matches = 0
    for e in records:
        if e.arm!=1 or e.uid not in selected:
            continue
        member = selected[e.uid]
        check(int(member['birth'])==e.tick-e.choice,'independent timing')
        if not strict(e):
            check((e.uid,e.choice) not in pivots, 'tied fifth vote')
            continue
        p = pivots[e.uid,e.choice]
        check([int(p[k]) for k in ('tick','before','after','margin','altered_margin',
                                    'parent_here','fatal')]==
              [e.tick,e.actual_action,e.altered_action,e.actual_margin,e.altered_margin,
               e.actual_parent,1-e.actual_alive], 'pivot disagreement')
        matches+=1
    check(matches>0,'no independent matches')
    return matches


def summarize(work):
    focus,others,archive = [],[],{}
    checked = Counter()
    witnesses = io.StringIO()
    writer = csv.writer(witnesses,lineterminator='\n')
    writer.writerow(['seed',*EVENT._fields])
    for row in n.d5.assignments():
        seed = int(row['seed'])
        raw = paired(work,str(seed)+'.forks')
        coverage,events = parse(raw,row)
        (focus if seed==FOCUS else others).extend(events)
        if seed!=FOCUS:
            checked.update(coverage._asdict())
        archive[str(seed)] = dict(coverage=coverage._asdict(),sha256=sha256(raw).hexdigest(),
                                  six=compare([r for r in events if r.arm==0 and strict(r)]))
        for r in events:
            if r.arm==0 and (r.actual_parent!=r.altered_parent or r.actual_alive!=r.altered_alive):
                writer.writerow([seed,*r])
    check(len(archive)==17 and focus and others,'roster')
    output = dict(archives=archive,focus=describe(focus),others=describe(others),
                  other_coverage=dict(checked),first_pivots_crosschecked=crosscheck(focus),
                  sources={m:(work/m/'sources').read_text().strip() for m in n.d5.MODES})
    return {'summary.json':json.dumps(output,indent=2,sort_keys=True)+'\n',
            'pivotal.csv':witnesses.getvalue()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--record',action='store_true')
    args = parser.parse_args()
    for name,text in summarize(args.work).items():
        if args.record:
            (HERE/name).write_text(text)
        check((HERE/name).read_bytes()==text.encode(),name+' drift')
        print(name,sha256(text.encode()).hexdigest())


if __name__=='__main__':
    main()
