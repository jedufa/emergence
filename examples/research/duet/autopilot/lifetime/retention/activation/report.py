"""Summarize the event clocks without letting a later child enter the short horizon."""
from collections import Counter, defaultdict

from .cohort import b, check


def groups(members):
    return {
        'carriers': [x for x in members if x['carrier']],
        'nonfocal': [x for x in members if x['carrier'] and x['uid']!=b.UID],
        'focal': [x for x in members if x['uid']==b.UID],
        **{group+'_'+label:[x for x in members if x[group] and x['carrier']==flag]
           for group in ('mixed','matched') for label,flag in (('carriers',1),('others',0))}
    }


def clock(x, narrow):
    birth = x['birth']
    limit = x['cutoff_tick'] if narrow else 72000
    kids = []
    for pair in x['births'].split():
        uid,tick = map(int,pair.split('@'))
        if not narrow or uid<=x['uid']+1024:
            kids.append(tick-birth)
    choices = min(x['choices'],limit-birth)
    check(all(0<j<=choices for j in kids) and sorted(kids)==kids and
          len(kids)==x['children_1024' if narrow else 'children'], 'child clock')
    return choices, kids


def timing(members, events, narrow):
    counts = dict(people=0, choices=0, parents=0, children=0, events=0, distinct_choices=0,
                  affected=0, before=0, on=0, after=0, childless=0, parents_without=0,
                  children_before=0, children_on=0, children_after=0, children_without=0,
                  parents_later=0, events_at_birth=0, people_at_birth=0)
    for x in members:
        if narrow and not x['cutoff_tick']:
            continue
        length, kids = clock(x,narrow)
        ages = [t for t in events[x['uid']] if t<=length]
        counts['people'] += 1
        counts['choices'] += length
        counts['events'] += len(ages)
        counts['distinct_choices'] += len(set(ages))
        counts['parents'] += int(bool(kids))
        counts['children'] += len(kids)
        if not ages:
            counts['parents_without'] += int(bool(kids))
            counts['children_without'] += len(kids)
            continue
        first = min(ages)
        counts['affected'] += 1
        if not kids:
            counts['childless'] += 1
            continue
        counts['before' if first<kids[0] else 'on' if first==kids[0] else 'after'] += 1
        for child in kids:
            counts['children_before' if child<first else
                   'children_on' if child==first else 'children_after'] += 1
        counts['parents_later'] += int(first<kids[-1])
        overlap = set(kids).intersection(ages)
        counts['events_at_birth'] += len(overlap)
        counts['people_at_birth'] += int(bool(overlap))
    check(counts['parents']==sum(counts[k] for k in ('before','on','after','parents_without'))
          and counts['children']==sum(counts['children_'+k] for k in ('before','on','after','without')),
          'timing partition')
    return counts


def events(members,pivots,delays):
    labels = ('choice87','rest','mute','original','delay6','delay83','exchange6','exchange83')
    recorded = {k:defaultdict(list) for k in labels}
    for x in members:
        i = x['uid']
        if x['choices']>=b.TARGET:
            recorded['choice87'][i].append(b.TARGET)
        if x['original']=='hit':
            recorded['original'][i].append(b.TARGET)
        recorded['mute'][i].extend(map(int,x['mute_choices'].split()))
    for p in pivots:
        recorded['rest'][p['uid']].append(p['choice'])
    for hit in delays:
        for g in (6,83):
            if hit['gap']>=g:
                recorded['delay'+str(g)][hit['uid']].append(hit['choice'])
                if hit['transfer']:
                    recorded['exchange'+str(g)][hit['uid']].append(hit['choice'])
    for x in members:
        for key,label in (('mute','mute'),('rest','rest'),('delayed','delay6')):
            times = recorded[label][x['uid']]
            check(len(times)==x[key] and min(times,default=0)==x['first_'+key]
                  and all(0<j<=x['choices'] for j in times), 'individual counts')
    return recorded


def totals(members,pivots,delays):
    ids = {x['uid'] for x in members}
    stats = {k:sum(x[k] for x in members) for k in ('choices','alive','same_pair','children',
              'rest','mute','edits','merged','end','changed','strict','available6','available83')}
    stats.update(people=len(members), no_choice=sum(not x['choices'] for x in members),
                 parents=sum(bool(x['children']) for x in members),
                 original=dict(Counter(x['original'] for x in members)),
                 width5=sum(x['width']>=5 for x in members),
                 with_edits=sum(x['edits']>0 for x in members))
    direct = [p for p in pivots if p['uid'] in ids]
    stats['rest_to'] = dict(Counter(f"{p['before']}-{p['after']}" for p in direct))
    stats['fatal_pivots'] = sum(p['fatal'] for p in direct)
    stats['parent_pivots'] = sum(p['parent_here'] for p in direct)
    for g in (6,83):
        hits = [h for h in delays if h['uid'] in ids and h['gap']>=g]
        transfers = [h for h in hits if h['transfer']]
        gather_rest = [h for h in hits if (h['before'],h['after'])==(5,0)]
        stats['gap'+str(g)] = dict(cases=len(hits), transfers=len(transfers),
            decisions=len({(h['uid'],h['choice']) for h in hits}),
            people=len({h['uid'] for h in hits}), gather_rest=len(gather_rest),
            gather_rest_transfer=sum(h['transfer'] for h in gather_rest),
            gather_rest_people=len({h['uid'] for h in gather_rest}),
            pivotal=sum(h['rest_pivot'] for h in hits),
            longest=max((h['gap'] for h in hits),default=0))
    return stats


def summarize(members,pivots,delays):
    series = events(members,pivots,delays)
    summary, table = {}, []
    for name,rows in groups(members).items():
        summary[name] = totals(rows,pivots,delays)
        for narrow in (False,True):
            for label,times in series.items():
                counts = timing(rows,times,narrow)
                if counts['people']:
                    table.append(dict(group=name,window='1024' if narrow else 'full',test=label,**counts))
    return summary,table
