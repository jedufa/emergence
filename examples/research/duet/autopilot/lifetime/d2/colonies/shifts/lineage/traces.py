"""Reconstruct the information and alternatives available on observed turns."""
from collections import Counter, defaultdict, namedtuple
from dataclasses import asdict

from ..theory import exact
from ..theory.rules import action,advance,preferred,check
from .ancestry import bit_change

Event = namedtuple('Event', 'id tick slot cue sign mode pre take gain post energy child')
FIELDS = ('ticks','blanks','switches','returns','right_returns','signed','right',
          'harmful','good','one_gap','one_gap_harm','updates','queries',
          'right_queries','delta','births','edit_used','pending')


def read(work):
    groups = defaultdict(list)
    with (work/'observed.txt').open() as f:
        for record in f:
            e = Event(*map(int,record.split()))
            groups[e.id].append(e)
    return groups


def labels(g):
    rows = exact.rows_of(g)
    return [(rows[s]==4)+2*(rows[s]!=rows[exact.destination(g,s,0,False)]) for s in range(4)]


def payment(take,cue,sign):
    return -1 if not take else (6 if cue==sign else -10)


def observe(lives,x,events):
    """No hidden inputs to either decision. Check both raw and decoded states."""
    table = labels(x.g)
    check(x.level==2 and len(events)==x.turns, 'incomplete switch history')
    state,sign,mode,energy = 0,x.sign,x.mode,64
    last_sign, distance, returning = None,0,False
    saved, start = None,None
    records = []
    summary = Counter()
    bit = bit_change(lives[x.parent].g,x.g) if x.parent else None
    for j,e in enumerate(events,1):
        check((e.id,e.tick,e.pre)==(x.id,x.born+j,state), 'broken state trace')
        check(e.slot==events[0].slot and energy>0, 'residence')
        before = table[state]
        switch = e.mode!=mode
        if not e.cue:
            check(not returning and j!=1, 'blank timing')
            mode = e.mode
            if mode:
                sign = -sign
            distance += 1
        check((e.mode,e.sign)==(mode,sign), 'hidden transition')
        take = action(before,e.cue)
        check(take==(x.g>>(3*state+1+e.cue)&1)==e.take, 'choice')
        check(payment(take,e.cue,sign)==e.gain, 'payment')
        energy += e.gain
        rose = e.gain>0
        if energy>0:
            state = exact.destination(x.g,state,e.cue,rose)
            check(table[state]==advance('switch',before,e.cue,rose), 'decoded update')
        if energy>=128:
            check(e.child and lives[e.child].parent==x.id and lives[e.child].born==e.tick,
                  'daughter mismatch')
            energy -= 64
        else:
            check(not e.child,'unexpected birth')
        check((state,energy)==(e.post,e.energy), 'physical trace')
        check((energy<=0)==(x.status=='D' and j==x.turns), 'death')
        correct = int(take==(sign==e.cue)) if e.cue else None
        evidence = ''
        if take:
            evidence = ('first' if last_sign is None else 'repeat' if not distance else
                        'one_gap' if distance==1 else 'multiple')
            if evidence=='one_gap':
                check((last_sign!=sign)==mode, 'single-gap evidence')
            last_sign,distance = sign,0
        # The fork is compared on its first post-blank query only. Up to
        # that decision, actions and thus feedback must agree exactly.
        alt,delta,from_tick = None,None,None
        if saved is not None:
            decision = action(saved,e.cue)
            if returning:
                alt,from_tick = decision,start
                check(alt!=take, 'expected opposite query choices')
                delta = e.gain-payment(alt,e.cue,sign)
                summary.update(queries=1,right_queries=correct,delta=delta)
                saved = None
            else:
                check(decision==take, 'fork diverged before return')
                saved = advance('switch',saved,e.cue,rose)
        if e.gain==-10 and energy>0:
            check(saved is None and table[state]==before^3, 'mode update')
            saved,start = table[state]^2,e.tick
            summary['updates'] += 1
        used = False
        if bit is not None:
            index = 3*e.pre+1+e.cue
            used = bit==index or (energy>0 and (bit-12)//2==2*index+rose)
        summary.update(ticks=1,blanks=not e.cue,switches=switch,returns=returning,
                       right_returns=bool(returning and correct),signed=bool(e.cue),
                       right=bool(correct),harmful=e.gain==-10,good=rose,
                       one_gap=evidence=='one_gap',one_gap_harm=evidence=='one_gap' and not rose,
                       births=bool(e.child),edit_used=used)
        records.append(dict(**e._asdict(),switch=int(switch),pref=preferred(before),
                            predicts_flip=before>>1,returning=int(returning),right=correct,
                            evidence=evidence,edit_used=int(used),from_tick=from_tick,
                            alt_take=alt,delta=delta))
        returning = not e.cue
    summary['pending'] = int(saved is not None)
    check(summary['updates']==summary['pending']+summary['queries'], 'unaccounted fork')
    check(summary['births']==x.births, 'observed births')
    return records,{k:summary[k] for k in FIELDS}


def through(records,tick):
    """Include the tick that produced the continuing child."""
    brief = Counter()
    for r in records:
        if r['tick']>tick:
            break
        brief.update(ticks=1,blanks=not r['cue'],switches=r['switch'],returns=r['returning'],
                     right_returns=r['returning'] and r['right'],signed=bool(r['cue']),
                     right=bool(r['right']),harmful=r['gain']==-10,good=r['gain']==6,
                     one_gap=r['evidence']=='one_gap',
                     one_gap_harm=r['evidence']=='one_gap' and r['gain']==-10,
                     births=bool(r['child']),edit_used=r['edit_used'])
        if r['gain']==-10 and r['energy']>0:
            brief['updates'] += 1
        if r['from_tick']:
            brief.update(queries=1,right_queries=r['right'],delta=r['delta'])
    brief['pending'] = brief['updates']-brief['queries']
    return {k:brief[k] for k in FIELDS}


def classify_forks(records,tick,counts):
    """Describe the information preceding an update, independent of its value."""
    source = {}
    for r in records:
        if r['tick']>tick:
            break
        if r['gain']==-10 and r['energy']>0:
            source[r['tick']] = r['evidence']
            counts[r['evidence']]['updates'] += 1
        if r['from_tick'] is not None:
            counts[source[r['from_tick']]].update(queries=1,right=r['right'],delta=r['delta'])


def report(lives,line,first,groups):
    full = [i for i in line if lives[i].level==2]
    targets = [first,full[0],full[-1]]
    check(set(groups)==set(full+[first]), 'unexpected trace IDs')
    summaries,totals = {},[]
    forks = {s:defaultdict(Counter) for s in ('life','to_birth')}
    steps = dict(zip(line,line[1:]))
    for i in full+[first]:
        x = lives[i]
        records,stats = observe(lives,x,groups[i])
        check(through(records,x.end)==stats,'tick aggregation')
        summaries[i] = stats
        if i not in steps or i==first:
            continue
        next_id = steps[i]
        child = lives[next_id]
        check(records[child.born-x.born-1]['child']==next_id, 'lineage continuation')
        for span,counts in [('life',stats),('to_birth',through(records,child.born))]:
            totals.append(dict(id=i,child=next_id,span=span,**counts))
            classify_forks(records,x.end if span=='life' else child.born,forks[span])
    selected = None
    screened = 0
    for i in reversed(full[:-1]):
        screened += 1
        if summaries[i]['switches']>=2 and summaries[i]['returns']>=4:
            selected = i
            targets.append(i)
            break
    overview = dict(examined=screened,chosen=selected,full_ancestors=len(full)-1)
    for span in ('life','to_birth'):
        rows = [r for r in totals if r['span']==span]
        overview[span] = {k:sum(r[k] for r in rows) for k in FIELDS}
        by_source = {k:dict(v) for k,v in sorted(forks[span].items())}
        for key in ('updates','queries','delta'):
            check(sum(r.get(key,0) for r in by_source.values())==overview[span][key], 'fork count')
        overview[span]['by_evidence'] = by_source
        overview[span]['at_least_two_switches'] = sum(r['switches']>=2 for r in rows)
        overview[span]['any_one_gap'] = sum(r['one_gap']>0 for r in rows)
        overview[span]['any_query'] = sum(r['queries']>0 for r in rows)
        overview[span]['positive_delta'] = sum(r['delta']>0 for r in rows)
        overview[span]['negative_delta'] = sum(r['delta']<0 for r in rows)
    logs,details = [],[]
    for i in dict.fromkeys(targets):
        x = lives[i]
        records,stats = observe(lives,x,groups[i])
        logs.extend(records)
        details.append(dict(asdict(x),**stats,continuing_child=steps.get(i),
                            flip_ticks=[r['tick'] for r in records if r['switch']],
                            loss_ticks=[r['tick'] for r in records if r['gain']==-10]))
    return dict(overview=overview,cases=details),logs,totals
