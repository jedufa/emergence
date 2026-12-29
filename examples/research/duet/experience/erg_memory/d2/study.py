"""Recover nested durations from the six verified pair sums per cut."""
import argparse
import json
from pathlib import Path

from .. import check_exports
from ..lineage import session
from ..lineage.blocks import verify as blocks, pilot
from ..transfer import evidence as previous
from . import design as d

t, v = d.t, d.v
check, keys = t.check, t.RULES
NAMES = ('B','C','F','LB','LC','LF')
PAIRS = tuple((keys[a],keys[b]) for a,b in d.PAIRS)
CAP = t.q.duration.H - 1


def verify(exports=None):
    old, more, _ = previous.verify()
    data = v.verify(d.HERE)
    plans = d.plans()
    previous.joint({**old, **more}, data, order=tuple(plans))
    for name,p in plans.items():
        check(p == v.read(d.HERE/'plans'/(name+'.json')), 'changed design')
        if name in data:
            plan, r = data[name]
            check(plan == p and r['source_revision'] == d.SOURCE, 'deployment drift')
    if exports is not None:
        check(check_exports.check_all(exports, data) == len(data), 'export count')
    return old, more, data


def ordinary_joint(c):
    a,b,f = (keys[k] for k in 'BCF')
    return t.a.joint_bounds(c.size,c.alive[a],c.alive[b],c.alive[f],
                            c.intersection(a,b),c.intersection(a,f),c.intersection(b,f))


def project(c, z):
    out = t.a.Cohort(c.size)
    out.entry = c.entry.copy()
    out.alive = {keys[k]: c.alive[keys[k]] for k in NAMES}
    for left,right in PAIRS:
        count = c.intersection(left,right)
        check(count is not None, 'missing pair')
        out.shared[frozenset((left,right))] = count
        out.pair(left,right)
    ordinary_joint(out)
    return out, {keys[k]:z[keys[k]] for k in NAMES if keys[k] in z}


def triangle(work):
    bc,cf,fb,bl,cl,fl = [work[(keys[i],keys[j])] for i,j in d.PAIRS]
    twice = bc + fb - cf
    check(twice % 2 == 0, 'noninteger triangle')
    b = twice//2
    c,f = bc-b,fb-b
    values = (b,c,f,bl-b,cl-c,fl-f)
    check(min(values) >= 0, 'negative duration')
    return {keys[k]:z for k,z in zip(NAMES,values,strict=True)}


def prefix(data,n):
    c = t.a.Cohort(n)
    work = {}
    for name,(p,r) in data.items():
        if p['founders'] == n:
            c.add(p,r)
            work[name] = tuple(v.check_plan(p).values()), r['performance']['logical_world_ticks']
    check(len(work) == 6, 'unobserved pair')
    z = triangle(dict(work.values()))
    solved, rank = t.q.reduce_system(work)
    check(z == solved and rank == 6, 'independent solution')
    t.q.development(c,work,z)
    return project(c,z)


def subtract(hi,lo):
    c,z = hi
    if lo is not None:
        earlier, first = lo
        c = c.net(earlier)
        z = {k:z[k]-first[k] for k in z.keys() & first.keys()}
    check(not z or len(z) == 6 and min(z.values()) >= 0, 'incomplete work difference')
    ordinary_joint(c)
    t.q.development(c,{},z)
    return c,z


def account(c,z):
    result = {}
    for key in 'BCF':
        left, right = keys[key], keys['L'+key]
        pair = c.pair(left,right)
        check(pair is not None, 'no same-growth counts')
        n = c.entry[left[0]]
        x, y = c.alive[left], c.alive[right]
        plus, minus = pair['losses'],pair['gains']
        neither = n-pair['retained']-plus-minus
        check(neither >= 0 and n <= c.size, 'impossible failures')
        row = dict(entered=n, ordinary=x, substituted=y, both=pair['retained'],
                   failed_both=neither)
        if z:
            delta = z[left]-z[right]
            diff = t.q.duration.contrast(delta,n,x,y,(plus,minus),c.size)
            low = max(delta-CAP*plus, -CAP*neither)
            high = min(delta+CAP*minus, CAP*neither)
            check(diff['joint_failure_ticks_bounds']==[low,high], 'failure accounting')
            row.update(diff)
        else:
            row.update(ticks=None, feasible_ticks=[-CAP*(n-x),CAP*(n-y)])
        result[key] = row
    return dict(assigned=c.size, work={k:z[keys[k]] for k in NAMES if z}, modes=result)


def report(old, more, data):
    cuts = {n:project(*blocks.collect(old,n)) for n in (792,2048,8192)}
    cuts[38] = project(pilot.pilot(old)[0],{})
    for n in d.SIZES:
        if sum(p['founders']==n for p,_ in data.values()) == 6:
            cuts[n] = prefix(data,n)
    # The four 5,120 panels identify only a subset. Guard the known cells
    # inside the new boundaries without guessing the missing intersections.
    partial = t.a.Cohort(5120)
    work = {}
    for name,(p,r) in more.items():
        if p['founders'] == 5120 and r['state'] == 'completed':
            partial.add(p,r)
            work[name] = tuple(v.check_plan(p).values()), r['performance']['logical_world_ticks']
    known, _ = t.q.reduce_system(work)
    below = max(k for k in cuts if k<5120)
    above = min(k for k in cuts if k>5120)
    for k in NAMES:
        a = keys[k]
        if a in known:
            check(cuts[below][1][a] <= known[a] <= cuts[above][1][a], 'partial work conflict')
        if a in partial.alive:
            check(cuts[below][0].alive[a] <= partial.alive[a] <= cuts[above][0].alive[a],
                  'partial survival conflict')
    def interval(i,j):
        return account(*subtract(cuts[j],cuts.get(i)))
    bounds = [0]+sorted(cuts)
    parts = {f'{i}_{j}':interval(i,j) for i,j in zip(bounds,bounds[1:])}
    parts['0_792'] = interval(0,792)
    for k in 'BCF':
        # No 38-prefix timing contrast is identified by its four panels.
        measured = parts['0_792']['modes'][k]['ticks']
        a,b = (parts[name]['modes'][k] for name in ('0_38','38_792'))
        for one,other in ((a,b),(b,a)):
            lo,hi = one['feasible_ticks']
            x,y = other['feasible_ticks']
            one['bounded_ticks'] = [max(lo,measured-y),min(hi,measured-x)]
            check(one['bounded_ticks'][0] <= one['bounded_ticks'][1], 'pilot conflict')
    main = {f'{i}_{i+2048}':interval(i,i+2048) for i in range(0,8192,2048)
            if (i==0 or i in cuts) and i+2048 in cuts}
    full = interval(0,8192)
    if len(main) == 4:
        for k in NAMES:
            check(sum(r['work'][k] for r in main.values()) == full['work'][k], 'work sum')
        for k in 'BCF':
            for field in ('entered','ordinary','substituted','both','failed_both','ticks'):
                check(sum(r['modes'][k][field] for r in main.values()) == full['modes'][k][field],
                      'survival sum')
    rows = [r for g in main.values() for r in g['modes'].values()]
    all_positive = all(x['ticks'] > 0 for x in rows)
    some = any(x['joint_failure_ticks_bounds'][0] > 0 for x in rows)
    negative = all(x['joint_failure_ticks_bounds'][1] <= 0 for x in rows)
    return dict(usage=session.count(list(data.values())),
                missing=[k for k in d.plans() if k not in data],
                prefixes=sorted(cuts), main=main, breakdown=parts, total=full,
                prediction_one='rejected' if not all_positive else
                               'supported' if len(main)==4 else 'incomplete',
                prediction_two='supported' if some else
                               'rejected' if negative and len(main)==4 else 'open')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exports',type=Path)
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--progress',action='store_true')
    args = parser.parse_args()
    result = report(*verify(args.exports))
    text = json.dumps(result,indent=2,sort_keys=True)+'\n'
    path = d.HERE/'results.json'
    if args.record:
        check(not args.progress, 'cannot record progress')
        with path.open('x') as out:
            out.write(text)
    if not args.progress:
        check(path.read_text()==text, 'recorded results changed')
    print(result['usage'], result['prediction_one'],result['prediction_two'])
    for k,g in result['breakdown'].items():
        print(k,[(x['ticks'],x.get('joint_failure_ticks_bounds')) for x in g['modes'].values()])


if __name__ == '__main__':
    main()
