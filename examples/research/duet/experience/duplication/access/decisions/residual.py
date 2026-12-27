"""Combine independent output edits with a signed, relative terminal correction."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.access.decisions import tighter as q
from examples.research.duet.experience.origin_link.trace import sign, require

s = q.screen


def change(v,x,y,m):
    return int(v/2)*(y-x)+m*y


def expand(wires,t,deviation):
    x,edges = wires[t]
    return wires+((sign(x+deviation[0]),
                   tuple((j,sign(dict(edges).get(j,0)+d))
                         for j,d in enumerate(deviation[1:]))),)


def pair(row):
    return tuple(q.revisit.parse(row['strand'+str(i)]) for i in range(2))


def proposed(rows):
    margin = {(r['field'],r['comparison']):tuple(map(int,r['native'].split()))
              for r in q.read(HERE/'native.csv')}
    for r in rows:
        wires,motors = s.circuit(pair(r))
        n = len(wires)
        if n==6:
            continue
        base = tuple(map(int,r['scores'].split()))
        native = margin[r['field'],r['comparison']]
        hist = tuple(map(int,r['history'].split()))
        prior = s.replay(wires,hist)
        prior_winner = int(r['action'])
        counts = Counter()
        for rel,silent in zip(q.proposals(r,'relative'),q.proposals(r,'silent'),strict=True):
            require(rel[1:]==silent[1:],'different proposals')
            _,weight,t,pos,d = rel
            require(weight==32,'weight')
            a,m = [0]*(n+1),[0]*7
            if pos<=n:
                a[pos]=d
            else:
                m[pos-n-1]=d
            h = s.replay(expand(wires,t,a),hist)
            require(h[:-1]==prior,'old state changed')
            v = tuple(base[k]+96*change(u,sign(h[t]),sign(h[-1]),m[k])
                      for k,u in enumerate(motors[t]))
            require(v==(rel if pos<=n else silent)[0],'hybrid identity')
            winner = max(q.ACTIONS,key=lambda k:native[k]+v[k])
            counts['input' if pos<=n else 'motor'] += winner!=prior_winner
            counts['proposals'] += 1
        yield [*[r[k] for k in q.KEYS],counts['proposals'],counts['input'],counts['motor']]


@lru_cache(None)
def cross(focal,original,partner,histories):
    n = focal[0]
    old,motors = s.circuit((focal,original))
    new,out = s.circuit((focal,partner))
    require(len(new)==n,'partner width')
    total,leak,contrast = 0,0,0
    for t in range(n):
        relative = expand(new,t,[0]*(n+1))
        fixed = new+(old[t],)
        half = tuple(int(u/2) for u in motors[t])
        for h in histories:
            total += 1
            base = s.replay(new,h)
            twin = s.replay(relative,h)
            dropped = s.replay(relative[:-1],h)
            require(twin[:-1]==dropped==base and twin[-1]==twin[t],'relative state')
            require(all(change(u,sign(base[t]),sign(twin[-1]),0)==0 for u in out[t]),'neutral')
            y = s.replay(fixed,h)[-1]
            delta = [u*(sign(y)-sign(base[t])) for u in half]
            leak += any(delta)
            contrast += min(delta)!=max(delta)
    return total,leak,contrast


def crosses(rows):
    all_strands = [x for r in rows for x in pair(r)]
    histories = tuple(sorted({tuple(map(int,r['history'].split())) for r in rows}))
    counts = Counter()
    unique = set()
    for r in rows:
        g = pair(r)
        for i in range(2):
            focal = g[i]
            if not 1<=focal[0]<=5:
                continue
            counts['eligible_strands'] += 1
            unique.add(focal)
            for partner in all_strands:
                if partner[0]>focal[0]:
                    continue
                total,leak,contrast = cross(focal,g[1-i],partner,histories)
                counts['pairings'] += 1
                counts['template_histories'] += total
                counts['fixed_vector_changes'] += leak
                counts['fixed_contrast_changes'] += contrast
    require(counts['fixed_contrast_changes']>0,'missing fixed counterexample')
    counts.update(all_strands=len(all_strands),distinct_strands=len(set(all_strands)),
                  distinct_eligible=len(unique),histories=len(histories),relative_changes=0,
                  deletion_changes=0)
    return counts


def bounds():
    values = []
    for u,x,y,m in product(range(-6,7),range(-1,2),range(-1,2),range(-3,4)):
        v = u*x+change(u,x,y,m)
        require(v==(u-int(u/2))*x+(int(u/2)+m)*y,'transfer')
        require(m or x!=y or v==u*x,'initial expression')
        values.append(v)
    return {'combinations':len(values),'min':min(values),'max':max(values)}


def analyze():
    rows = q.read(q.revisit.HERE/'choices.csv')
    effects = list(proposed(rows))
    effects_summary = dict(zip(['proposals','input','motor'],
                               [sum(row[i] for row in effects) for i in (-3,-2,-1)]))
    require(effects_summary==dict(proposals=4680,input=202,motor=230),'prediction')
    result = dict(choices=effects_summary,alleles=crosses(rows),range=bounds())
    return {'residual.csv':q.encode([*q.KEYS,'proposals','changed_input','changed_motor'],effects),
            'residual.json':(json.dumps(result,indent=2,sort_keys=True)+'\n').encode()}


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    args = cli.parse_args()
    for name,payload in analyze().items():
        if args.record:
            with (HERE/name).open('xb') as f:
                f.write(payload)
        require(payload==(HERE/name).read_bytes(),name)
        if name.endswith('.json'):
            print(payload.decode())
