"""Choose a readout in the source only. Change the environment without reselecting."""
from collections import Counter

from .reconstruct import SETTINGS, require, unique
from .uncertainty import lower, sign

SIMPLE = ('silent','two','latest')
TRIPS = {'anchor':[(0,3)],'map':[(j,j^1) for j in range(4)],
         'order':[(j,j^2) for j in range(4)],'both':[(j,j^3) for j in range(4)]}


def simple(r):
    # The smallest intact-minus-alternative margin is the highest alternative.
    return min(SIMPLE,key=lambda arm:r[arm+'_margin'])


def select(source):
    chosen = simple(source)
    return chosen, ('intact' if source[chosen+'_margin']>0 else chosen)


def advantage(record, chosen, rival, metric):
    def margin(arm):
        return 0 if arm=='intact' else record[arm+'_'+metric]
    return margin(rival)-margin(chosen)


def journey(source,target):
    baseline, chosen = select(source)
    oracle = simple(target)
    result = Counter(added=int(chosen=='intact'),source=source[baseline+'_margin']
                     if chosen=='intact' else 0)
    for name,rival in [('original',baseline),('silent','silent'),('intact','intact'),('hindsight',oracle)]:
        result[name] = advantage(target,chosen,rival,'margin')
        result[name+'_survival'] = advantage(target,chosen,rival,'survival')
        result[name+'_fee_removed'] = result[name]+advantage(target,chosen,rival,'debit')
    if chosen=='intact':
        result['better'] = int(result['original']>0)
        result['worse'] = int(result['original']<0)
        result['fails_hindsight'] = int(result['original']>0>=result['hindsight'])
    return result


def compare_menu(groups,trips):
    origins = []
    for group in groups:
        totals = Counter()
        for start,end in trips:
            totals.update(journey(group[start],group[end]))
        origins.append(totals)
    out = {k:sum(r[k] for r in origins) for k in ('added','better','worse','fails_hindsight','source')}
    out['opportunities'] = len(groups)*len(trips)
    for name in ('original','silent','intact','hindsight'):
        values = [r[name] for r in origins]
        wins,losses = sum(v>0 for v in values),sum(v<0 for v in values)
        n = len(values)
        out[name] = dict(signs=[wins,n-wins-losses,losses],living=sum(values),
                         survival=sum(r[name+'_survival'] for r in origins),
                         fee_removed=sum(r[name+'_fee_removed'] for r in origins),
                         omit=[sum(values)-max(values),sum(values)-min(values)])
        if name=='original' and trips==TRIPS['both']:
            # Two discordant margins, individual 97.5% Clopper-Pearson limits.
            def bottom(k):
                return lower(k,n,.0125)
            out[name].update(p=sign(wins,losses), net=(wins-losses)/n,
                             interval=[bottom(wins)+bottom(n-losses)-1,
                                       1-bottom(n-wins)-bottom(losses)])
    return out


def results(groups, previous):
    prior = unique(previous,('seed','setting'))
    seeds = sorted({r['seed'] for r in previous})
    require(len(seeds)==20 and len(prior)==80 and
            not set(seeds).intersection(g[0]['seed'] for g in groups),'overlap')
    selected = [[prior[s,k] for k in SETTINGS] for s in seeds]
    return {name:{k:compare_menu(panel,v) for k,v in TRIPS.items()}
            for name,panel in [('entrants',groups),('earlier',selected)]}
