"""Read verified public evidence and check every saved six-condition result."""
import json

if __package__:
    from . import stability as s, sums, bounds
else:
    import stability as s, sums, bounds

v,check = s.a.v,s.check
FRESH = ('fresh8192','blank8192','cross_copy','cross_blank','cross_fresh','exception','fresh_marks')


def summarize(rows):
    n = len(rows)
    records = [r for p,r in rows.values()]
    check(all(r['state']=='completed' and r['audit_state']=='verified_complete' for r in records),
          'requires complete reports')
    fields = ('logical_world_ticks','physical_world_ticks')
    out = {'panels':n, 'rows':sum(r['rows']['committed_rows'] for r in records)}
    out.update({k:sum(r['performance'][k] for r in records) for k in fields})
    return out


def performance(rows):
    latest = {k:rows[k] for k in FRESH if k in rows}
    totals = summarize(latest)
    check(all(p['founders']==8192 and p['max_batch_width']==128 and
              'prior_hold' not in r and r['performance']['failed_attempts']==0
              for p,r in latest.values()),'mixed layout or failure')
    logical = totals['logical_world_ticks']
    physical = totals['physical_world_ticks']
    for k in ('elapsed_seconds','active_batch_seconds'):
        time = sum(r['performance'][k] for _,r in latest.values())
        check(time>0, 'unmeasured time')
        totals[k] = round(time,4)
        totals['physical_ticks_per_'+k] = round(physical/time,1)
    totals['physical_savings_fraction'] = round((logical-physical)/logical,6)
    return totals


def verified():
    panels = v.verify()
    complete = {k:z for k,z in panels.items() if z[1]['state']=='completed'}
    c = s.load(panels)
    primary = s.measure(c,s.a.key_check(0,c.size)['touched'])
    check(primary==v.read(bounds.HERE/'results.json'), 'paired comparison drift')
    counts = bounds.observed(c)
    proofs = v.read(bounds.HERE/'certificates.json')
    check(list(counts)==proofs['margins'],'different margins')
    ranges = bounds.verify(proofs['certificates'],counts)
    check(ranges==v.read(bounds.HERE/'bounds.json'), 'different bounds')
    for i,j in s.combinations(range(3),2):
        label = s.label(s.RULES[i],s.RULES[j])
        key = 'reversal_'+bounds.NAMES[i]+'_'+bounds.NAMES[j]
        lower,upper = ranges[key]['bounds']
        low,high = primary['preservation'][label]['reversed_outer_bounds']
        check(low<=lower<=upper<=high,'incompatible bounds')
    work = sums.report(panels)
    # The published arithmetic belongs to the ten completed full-size
    # panels at the hold. New comparisons can identify additional terms.
    saved = v.read(bounds.HERE/'duration.json')
    names = set(sums.STUDY)-{'exception','fresh_marks'}
    check(set(saved['panels'])==names,'historical membership')
    prior = {k:x for k,x in panels.items() if x[0]['founders']!=8192 or k in names}
    check(sums.report(prior)==saved,'duration drift')
    return dict(complete=summarize(complete),fresh=performance(complete),
                missing=sorted(set(FRESH)-complete.keys()),
                paired=len(primary['paired']),sharp=sum(r['sharp'] for r in ranges.values()),
                unresolved_arms=sorted(s.a.label(x) for x in sums.ARMS
                                       if s.a.label(x) not in work['identified']))


if __name__ == '__main__':
    print(json.dumps(verified(),indent=2,sort_keys=True))
