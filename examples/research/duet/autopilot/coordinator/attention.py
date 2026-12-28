"""Small review queues. No outcome is available for ranking until the list is fixed."""
from fractions import Fraction
from prospect.policy import blind, share, response

FEATURES = ('seed','carriers','living','forecast','behavioral','response_n','response_d')
def blind_rows(rows):
    return [{k:r[k] for k in FEATURES} for r in rows if r['living']]

def queues(inputs):
    if any(set(x)!=set(FEATURES) for x in inputs):
        raise ValueError('Rank only with the pre-challenge columns')
    if not inputs: return {k:[] for k in ('combined','structural','behavioral','hash')}
    n = (len(inputs)+19)//20
    def top(xs, key):
        return [r['seed'] for r in sorted(xs, key=key)[:n]]
    blind_order = top(inputs, lambda x:(blind(x),x['seed']))
    sentinel = blind_order[0]
    def rank(x):
        return (-int(x['forecast']+x['behavioral']),-max(3*share(x),4*response(x)),x['seed'])
    candidates = [x for x in inputs if x['seed']!=sentinel]
    return dict(combined=[sentinel]+top(candidates,rank)[:n-1],
                structural=top(inputs,lambda x:(-share(x),x['seed'])),
                behavioral=top(inputs,lambda x:(-response(x),x['seed'])),hash=blind_order)

def evaluate(rows):
    xs=blind_rows(rows)
    q=queues(xs)
    outcomes={r['seed']:bool(r['end']) for r in rows if r['living']}
    if len(xs)!=len(outcomes): raise ValueError('Repeated founder')
    alive={k for k,v in outcomes.items() if v}
    def score(ids):
        selected=set(ids)
        return dict(n=len(selected),found=len(alive&selected),missed=sorted(alive-selected),
                    false_alarms=len(selected-alive),seeds=ids)
    def flags(f):
        return score([x['seed'] for x in xs if f(x['forecast'],x['behavioral'])])
    return dict(entrants=len(xs),survivors=len(alive),budgets={k:score(ids) for k,ids in q.items()},
                indicators=dict(structural=flags(lambda s,b:s),behavioral=flags(lambda s,b:b),
                                either=flags(lambda s,b:s or b),both=flags(lambda s,b:s and b)))
