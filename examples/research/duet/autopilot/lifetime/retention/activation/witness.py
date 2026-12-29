"""Small public tape for the longest observed first divergence."""
import json
from .cohort import b, check, r

COLUMNS = tuple('base'+str(i) for i in range(7))


def longest(delays):
    return min(delays,key=lambda h:(-h['gap'],h['uid'],h['edit']))


def record(delays,traces,born):
    hit = longest(delays)
    i = hit['uid']
    return r.source.table([dict(uid=i,choice=j,tick=born[i]+j,action=s.action,energy=s.energy,
                                **dict(zip(COLUMNS,s.base,strict=True)))
                           for j,s in enumerate(traces[i][:hit['choice']],1)])


def recount(delays,lines):
    hit = longest(delays)
    uid,n,edit = (hit[k] for k in ('uid','choice','edit'))
    check(len(lines)==n and all(x['uid']==uid and x['choice']==j and
          x['tick']==hit['tick']-n+j for j,x in enumerate(lines,1)), 'long witness identity')
    data = json.loads(r.source.SOURCE.read_bytes())
    pair = b.f.ancestry(data)[0][uid]
    trace = [(x['action'],x['energy'],[x[k] for k in COLUMNS]) for x in lines]
    check(trace[edit-1][1]==hit['reading'] and trace[edit][1]==hit['substitute'], 'reading')
    test = b.f.mechanism
    result = test.compare(pair,trace,edit,n,hit['substitute']-hit['reading'])
    rows = r.decode(pair)
    expected = []
    for label in ('factual','states'):
        readings = [x[1] for x in trace[:-1]]
        if label=='states':
            readings[edit-1] = hit['substitute']
        states = test.linear(readings,len(rows))
        check(states==result[label], 'closed form trajectory')
        scores = [r.score(rows,h,x[2])[0] for h,x in zip(states,trace,strict=True)]
        expected.append([s.index(max(s)) for s in scores])
    check(expected[0]==[x[0] for x in trace] and expected[0][:-1]==expected[1][:-1]
          and (expected[0][-1],expected[1][-1])==(hit['before'],hit['after'])
          and result['first']==n and test.margin(result['original'])==hit['margin']
          and test.margin(result['scores'])==hit['altered_margin'], 'long witness diverged')
    return result
