"""Count direct pivots and first divergent decisions by individual."""
from collections import Counter

from .cohort import b, check, r
from . import decisions as d


def measure(uid, cohort, born, trace):
    pair = cohort.pairs[uid]
    rows = r.decode(pair)
    model = r.source.model(pair)
    n = len(trace)
    rec = cohort.mixed.get(uid)
    children = cohort.children[uid]
    kids = {born[c] for c in children}
    birth = born[uid]
    endpoint = uid in cohort.archive['last']
    member = dict(uid=uid, carrier=int(uid in cohort.carriers),
                  same_pair=int(b.f.pair_key(pair)==b.f.pair_key(cohort.pairs[b.UID])),
                  mixed=int(bool(rec)), matched=rec['matched'] if rec else 0,
                  width=len(rows), birth=birth, choices=n, alive=int(endpoint),
                  children=len(children), first_child=min(kids,default=0),
                  children_1024=sum(c<=uid+1024 for c in children) if uid+1024 in born else '',
                  cutoff_tick=born.get(uid+1024,0),
                  births=' '.join(f'{c}@{born[c]}' for c in children))
    pivots, muted, delays = [], [], []
    for j,s in enumerate(trace,1):
        contribution, rest, mute = d.removal(rows,s)
        if rest:
            before, after, margin, altered = rest
            pivots.append(dict(uid=uid,choice=j,tick=birth+j,before=before,after=after,
                               margin=margin,altered_margin=altered,vote=contribution,
                               carrier=member['carrier'],parent_here=int(birth+j in kids),
                               fatal=int(not s.energy)))
        if mute:
            muted.append(j)
    pivotal = {x['choice'] for x in pivots}
    member.update(rest=len(pivots), first_rest=min(pivotal,default=0), mute=len(muted),
                  first_mute=min(muted,default=0), mute_choices=' '.join(map(str,muted)))

    status, hit = d.original(pair,trace)
    member.update(original=status, reading3=trace[2].energy if n>=3 and trace[2].energy else '')
    for k in ('choice','before','after','margin','altered_margin','transfer'):
        member['probe_'+k] = hit[k] if hit else ''
    if uid==b.UID:
        check(status=='hit' and (hit['gap'],hit['margin'],hit['altered_margin'],hit['transfer'])==
              (83,140,52,1), 'focal witness')

    counts = Counter()
    for i,(current,nxt) in enumerate(zip(trace,trace[1:])):
        if not nxt.energy or current.energy==nxt.energy:
            continue
        counts['edits'] += 1
        check(d.first_change(rows,model,trace,i,current.energy,n)==('merged',None), 'adjacent sham')
        outcome, hit = d.first_change(rows,model,trace,i,nxt.energy,n)
        counts[outcome] += 1
        if d.strict(hit):
            counts['strict'] += 1
        for g in (6,83):
            counts['available'+str(g)] += int(i+1+g < n)
        if not d.strict(hit) or hit['gap']<6:
            continue
        j = hit['choice']
        delays.append(dict(uid=uid, carrier=member['carrier'], tick=birth+j, **hit,
                           rest_pivot=int(j in pivotal), parent_here=int(birth+j in kids),
                           fatal=int(not trace[j-1].energy)))
    check(counts['edits']==counts['merged']+counts['end']+counts['changed'], 'edit accounting')
    for key in ('edits','merged','end','changed','strict','available6','available83'):
        member[key] = counts[key]
    member.update(delayed=len(delays), first_delayed=min((x['choice'] for x in delays),default=0),
                  max_delayed=max((x['gap'] for x in delays),default=0))
    return member, pivots, delays
