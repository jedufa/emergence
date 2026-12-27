"""Enumerate feasible winners using the deterministic first-maximum rule."""
import argparse
import csv
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2]
if not __package__:
    sys.path.insert(0,str(EXP.parents[3]))
from examples.research.duet.experience.filters.inheritance.coordinates import revisit
from examples.research.duet.experience.filters.inheritance import screen
from examples.research.duet.experience.opening.gradual.audit import encode
from examples.research.duet.experience.origin_link.trace import sign, require

ACTIONS = range(7)
KEYS = 'field comparison encoding step slot uid action age history'.split()
RULES = ('blank','silent','random','relative','transfer')


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def edges(scores,winner):
    return [(winner,j,scores[j]-scores[winner]+(j<winner)) for j in ACTIONS if j!=winner]


def witness(observations):
    # Edges encode N[i] >= N[j]+d. An improving path of length 7 implies a positive cycle.
    constraints = [e for v,k in observations for e in edges(v,k)]
    x = [0]*7
    for _ in ACTIONS:
        old = x.copy()
        for i,j,d in constraints:
            x[i] = max(x[i],old[j]+d)
        if x==old:
            for v,w in observations:
                require(max(ACTIONS,key=lambda j:x[j]+v[j])==w,'invalid winner witness')
            return tuple(x)
    return None


@lru_cache(None)
def possible(original,other,edited):
    result = tuple(k for k in ACTIONS if witness((original,other,(edited,k))) is not None)
    require(result,'no feasible winner')
    return result


def proposals(row,mode):
    pair = [revisit.parse(row['strand'+str(i)]) for i in range(2)]
    wires,motors = screen.circuit(pair)
    n = len(wires)
    hist = tuple(map(int,row['history'].split()))
    base = screen.scores(screen.contributions((wires,motors),hist,'joint'))
    require(base==tuple(map(int,row['scores'].split())),'memory mismatch')
    values = tuple(map(sign,screen.replay(wires,hist)))
    if n==6:
        return
    require(n==5,'archive width')
    for t,(sense,links) in enumerate(wires):
        inputs = [sense]+[dict(links).get(i,0) for i in range(n)]
        layouts = [[-1,1] if x and mode=='random' else [0 if mode=='blank' else x] for x in inputs]
        patterns = list(product(*layouts))
        for pattern in patterns:
            split = mode in ('relative','transfer')
            amount = [int(x/2) if split else 0 for x in motors[t]]
            for pos,delta in product(range(n+8),(-1,1)):
                w,m = list(pattern),amount.copy()
                if pos<=n:
                    w[pos] += delta
                else:
                    j = pos-n-1
                    m[j] = max(-3,min(3,m[j]+delta))
                graph = wires+((sign(w[0]),tuple((i,sign(x)) for i,x in enumerate(w[1:]))),)
                y = sign(screen.replay(graph,hist)[-1])
                debit = m if mode=='relative' else amount
                scores = tuple(base[k]+96*(m[k]*y-debit[k]*values[t]) for k in ACTIONS)
                yield scores,32//len(patterns),t,pos,delta


def evaluate():
    for path,digest in json.loads((HERE/'inputs.json').read_text()).items():
        require(sha256((EXP/path).read_bytes()).hexdigest()==digest,'input '+path)
    rows = read(EXP/'filters/inheritance/coordinates/choices.csv')
    audit = read(EXP/'filters/inheritance/coordinates/audit.csv')
    rows = [r for s in audit if int(s['first_step']) for r in rows
            if (r['field'],r['comparison'])==(s['field'],s['arm'])]
    prior = iter(read(HERE/'decisions.csv'))
    data,hits,totals = [],[],{k:Counter() for k in RULES}
    require(len(rows)==54,'record count')
    for i,row in enumerate(rows):
        other = rows[i^1]
        require(all(row[k]==other[k] for k in ('field','comparison','step','slot','uid','history')),'pair')
        (p,a),(q,b) = [(tuple(map(int,r['scores'].split())),int(r['action'])) for r in (row,other)]
        require(a!=b and witness(((p,a),(q,b))) is not None,'inconsistent pair')
        fields = [row[k] for k in KEYS]
        for mode in RULES:
            counts = Counter()
            for v,weight,t,pos,d in proposals(row,mode):
                candidates = possible((p,a),(q,b),v)
                weak = v[b]-v[a]>q[b]-q[a]
                require(not weak or a not in candidates,'missed strict certificate')
                counts['total'] += weight
                counts['weak'] += weight*weak
                counts['certain_change'] += weight*(a not in candidates)
                counts['certain_other'] += weight*(candidates==(b,))
                counts['certain_same'] += weight*(candidates==(a,))
                counts['unresolved'] += weight*(a in candidates and len(candidates)>1)
                if a not in candidates:
                    require(weight==32,'unexpected random hit')
                    hits.append(fields+[mode,b,t,pos,d,*v,' '.join(map(str,candidates)),int(weak)])
            if mode!='transfer':
                old = next(prior)
                require([old[k] for k in KEYS]==fields and
                        int(old['denominator'])==counts['total'],'coverage')
                if not counts['total']:
                    require(old['rule']=='ineligible','missing side')
                    data.append(fields+['ineligible',0,0,0,0,0,0])
                    break
                require(old['rule']==mode and int(old['forced'])==counts['weak'],'prior comparison')
            require(counts['certain_change']+counts['certain_same']+counts['unresolved']==counts['total'],
                    'partition')
            data.append(fields+[mode,*(counts[k] for k in COLUMNS)])
            totals[mode].update(counts)
    require(next(prior,None) is None,'unread observations')
    return {'tight.csv':encode(KEYS+['rule',*COLUMNS],data),
            'changes.csv':encode(KEYS+['rule','other','template','position','delta',
                                       *['score'+str(k) for k in ACTIONS],'possible','weak'],hits),
            'totals.csv':encode(['rule',*COLUMNS],
                                ([m,*(c[k] for k in COLUMNS)] for m,c in totals.items()))}


COLUMNS = 'total weak certain_change certain_other certain_same unresolved'.split()
if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    args = cli.parse_args()
    for name,payload in evaluate().items():
        if args.record:
            with (HERE/name).open('xb') as f:
                f.write(payload)
        require(payload==(HERE/name).read_bytes(),name)
        if name=='totals.csv':
            print(payload.decode())
