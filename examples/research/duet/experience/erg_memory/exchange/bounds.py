"""Sharp bounds for six binary survival outcomes from published margins."""
from itertools import combinations
from math import gcd
from pathlib import Path
import json

if __package__:
    from . import stability as s
else:
    import stability as s

HERE = Path(__file__).resolve().parent
check = s.check
NAMES = ('blank', 'copy', 'fresh')
PATTERNS = tuple(tuple((m>>i)&1 for i in range(6)) for m in range(64))


def counts(bits):
    return (1,*bits,*(a*b for a,b in combinations(bits,2)))


COLUMNS = tuple(map(counts, PATTERNS))


def measures(bits):
    a, b = bits[:3], bits[3:]
    either = sum(bool(i or j) for i,j in zip(a,b,strict=True))
    overlap = any(i and j for i,j in zip(a,b,strict=True))
    events = dict(any_success=any(bits), single_condition=sum(bits)==1,
                  all_six=all(bits), single_rule=either==1, changed=a!=b,
                  exchange_only=any(b) and not any(a), ordinary_only=any(a) and not any(b),
                  one_law=bool(any(a))!=bool(any(b)), common_rule=overlap,
                  both_laws_without_common=any(a) and any(b) and not overlap,
                  unchanged_split=len(set(a))==2 and a==b)
    for i,j in combinations(range(3),2):
        events['reversal_'+NAMES[i]+'_'+NAMES[j]] = (a[i]-a[j])*(b[i]-b[j])==-1
    return {k:int(v) for k,v in events.items()}


EVENTS = tuple(map(measures, PATTERNS))
OBJECTIVES = {k:tuple(d[k] for d in EVENTS) for k in EVENTS[0]}


def observed(cohort):
    stats = s.measure(cohort,0)
    check(not stats['missing'], 'incomplete six-way data')
    return (cohort.size, *(cohort.alive[i] for i in s.SIX),
            *(cohort.intersection(i,j) for i,j in combinations(s.SIX,2)))


def dot(a,b):
    return sum(i*j for i,j in zip(a,b,strict=True))


def integers(seq, n):
    check(len(seq)==n and all(type(x) is int for x in seq), 'integer vector')


def endpoint(record, observed_counts, objective, direction):
    """Prove a bound by aggregation, attain it with a nonnegative integer table."""
    check(set(record)=={'weights','scale','witness'},'unexpected fields')
    weights, scale, table = (record[k] for k in ('weights','scale','witness'))
    integers(observed_counts,22)
    integers(weights,22)
    integers(table,64)
    check(direction in (-1,1) and type(scale) is int and scale>0, 'direction or scale')
    check(gcd(scale,*weights)==1, 'reduce certificate')
    check(min(table)>=0,'negative count')
    check(tuple(dot(table,row) for row in zip(*COLUMNS,strict=True))==observed_counts,
          'witness does not reproduce observations')
    check(all(dot(weights,c)<=scale*direction*f
              for f,c in zip(objective,COLUMNS,strict=True)), 'invalid bound')
    implied = -((-dot(weights,observed_counts))//scale)
    attained = direction*dot(objective,table)
    check(implied <= attained, 'invalid endpoint')
    return direction*implied, direction*attained


def verify(records, margins):
    check(set(records)==set(OBJECTIVES),'missing or extra objective')
    answer = {}
    for name,obj in OBJECTIVES.items():
        check(set(records[name])=={'lower','upper'},'endpoint keys')
        lo,a = endpoint(records[name]['lower'],margins,obj,1)
        hi,b = endpoint(records[name]['upper'],margins,obj,-1)
        check(0<=a<=b<=margins[0],'witness disagreement')
        answer[name] = dict(bounds=[lo,hi],attained=[a,b],sharp=lo==a and hi==b)
    return answer


def main():
    c = s.load(s.a.v.verify())
    margins = observed(c)
    data = json.loads((HERE/'certificates.json').read_bytes())
    check(data['margins']==list(margins),'changed observations')
    results = verify(data['certificates'],margins)
    print(json.dumps(results,sort_keys=True,indent=2))


if __name__ == '__main__':
    main()
