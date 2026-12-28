"""Audit the minimum edit distances and counterfactual offspring opportunities."""
from collections import Counter, defaultdict
from functools import lru_cache
from fractions import Fraction
from itertools import combinations, product
from math import prod
from pathlib import Path
import argparse
import csv
import json
import struct
import sys
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.lineage import inspect_fork as inspect

LOCI=(0,10,19,22,31,33,24,29)
WIDTH=(1,2,2,3,3,3,3,3)
TARGET=(0,1,-1)
sign=inspect.sign


def need(test,why='invariant failed'):
    if not test:
        raise ValueError(why)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def get(path,rows):
    if path.exists():
        need(read(path)==[{k:str(v) for k,v in row.items()} for row in rows],str(path))
    else:
        with path.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def profile(s):
    n,v=s
    return (min(n,3),*(v[k] if k<len(v) else 0 for k in LOCI))


def encoded(a):
    return ' '.join(map(str,a))


def decode(s):
    a=tuple(map(int,s.split()))
    need(len(a)==9 and 0<=a[0]<=3 and all(-3<=v<=3 and (not v or a[0]>=n)
                                           for v,n in zip(a[1:],WIDTH)) and encoded(a)==s)
    return a


def extract(entry,pairs,second,out):
    need(pairs.read_bytes()==second.read_bytes(),'alternate birth histogram')
    actions=sorted(read(HERE.parent/'data/frame.actions.csv'),key=lambda a:int(a['slot']))
    raw=entry.read_bytes()
    positions=struct.unpack_from('<512H',raw,23744)
    ids=struct.unpack_from('<512Q',raw,32000)
    rows=[]
    for a,sides,h,hist in inspect.parse(entry,actions):
        slot=int(a['slot'])
        need(ids[slot]==int(a['agent']))
        x,y=map(profile,sides)
        if max(x[0],y[0])==3:
            need(polynomial(x,y)==tuple(inspect.coefficients(inspect.express(*sides))[2][:3]))
        rows.append(dict(slot=slot,agent=a['agent'],site=positions[slot],left=encoded(x),right=encoded(y)))
    out.mkdir(exist_ok=True)
    get(out/'fork.csv',rows)
    get(out/'births.csv',read(pairs))


def formula(z):
    x,y,v,t,u,w=z
    return t,x*u+y*w,x*v*w


def sums(left,right):
    return tuple(a+b for a,b in zip(left[1:7],right[1:7]))


def polynomial(left,right):
    return formula(tuple(map(sign,sums(left,right))))


def vote(a,b):
    return a[8]+b[8]-a[7]-b[7]


CONFIGS=[v for v in product((-1,0,1),repeat=6) if formula(v)==TARGET]


def cost(q,s):
    return max(0,1-s*q) if s else abs(q)


@lru_cache(None)
def distance(a,b):
    if max(a[0],b[0])<3:
        return None,()
    raw=sums(a,b)
    # Choose the closest signed circuit, allowing multiple unit edits at one site.
    candidates=[tuple(cost(q,s) for q,s in zip(raw,v)) for v in CONFIGS]
    d=min(map(sum,candidates))
    paths=set(p for p in candidates if sum(p)==d)
    # Independent check via exhaustive *physical* allele destinations. Work
    # backward from C=-1 and B=1 to avoid full strand Cartesian products.
    costs=[]
    for i,depth in enumerate(WIDTH[:6],1):
        best={-1:99,0:99,1:99}
        for u in range(-3,4) if a[0]>=depth else [0]:
            for v in range(-3,4) if b[0]>=depth else [0]:
                best[sign(u+v)]=min(best[sign(u+v)],abs(a[i]-u)+abs(b[i]-v))
        costs.append(best)
    best=999
    for x,w in product((-1,1),repeat=2):
        v=-x*w
        for y,u in ((0,x),(w,0)):
            p=[z[t] for z,t in zip(costs,(x,y,v,0,u,w))]
            best=min(best,sum(p))
    need(d==best and (d==0)==(polynomial(a,b)==TARGET),'minimum distance check')
    return d,tuple(sorted(paths))


def point_probs(a,b):
    if max(a[0],b[0])<3:
        return Fraction(0)
    # Denominator 256 per strand and address. An absent address stays zero.
    probs=[]
    for i,depth in enumerate(WIDTH[:6],1):
        counts=Counter()
        def edited(s):
            if s[0]<depth:
                return [(0,256)]
            return [(min(3,max(-3,s[i]+d)),w) for d,w in ((-1,1),(0,254),(1,1))]
        for (u,p),(v,q) in product(edited(a),edited(b)):
            counts[sign(u+v)]+=p*q
        need(sum(counts.values())==256**2)
        probs.append(counts)
    numerator=sum(prod(h[v] for h,v in zip(probs,cfg)) for cfg in CONFIGS)
    # Separately propagate each possible coefficient pair of the two lagged terms.
    joint=0
    for x,w in product((-1,1),repeat=2):
        joint+=probs[0][x]*probs[5][w]*probs[2][-x*w]*probs[3][0]*(
            probs[1][w]*probs[4][0]+probs[1][0]*probs[4][x])
    need(numerator==joint)
    return Fraction(numerator,256**12)


def adjacent(i,j):
    x,y=divmod(i,32)
    a,b=divmod(j,32)
    return (x==a and (y-b)%32 in (1,31)) or (y==b and (x-a)%32 in (1,31))


def tally(c,a,b,n):
    if not n:
        return
    c['pairs']+=n
    if polynomial(a,b)==TARGET:
        c['comparator']+=n
        c['positive_vote']+=n*(vote(a,b)>0)
    d,_=distance(a,b)
    c['absent' if d is None else 'distance_'+str(d)]+=n


def report(out,record):
    rows=read(out/'fork.csv')
    need([int(a['slot']) for a in rows]==list(range(512)))
    positions=[int(a['site']) for a in rows]
    need(len(set(positions))==512 and all(0<=v<1024 for v in positions))
    marks=defaultdict(set)
    for m in read(HERE.parent/'data/frame.marks.csv'):
        if int(m['site'])==31:
            need(int(m['value'])==-1 and int(m['writer'])==114612)
            j=int(m['slot'])
            need(rows[j]['agent']==m['agent'])
            marks[j].add(int(m['side']))
    agents=[(decode(r['left']),decode(r['right'])) for r in rows]
    counts={name:Counter(comparator=0,positive_vote=0) for name in
            ('fork','targets','all_crosses','adjacent','available','realized')}
    roads=Counter()
    for j,(a,b) in enumerate(agents):
        tally(counts['fork'],a,b,1)
        if not marks[j]:
            continue
        need(all(agents[j][i][5]==-1 for i in marks[j]))
        alt=list(sums(a,b))
        alt[4]+=len(marks[j])
        if polynomial(a,b)!=(-1,2,-1) or formula(tuple(map(sign,alt)))!=(-1,1,-1):
            continue
        tally(counts['targets'],a,b,1)
        d,paths=distance(a,b)
        direct=sum(abs(z[i]) for z in (a,b) for i in (4,5))
        road=tuple(abs(q) if i in (3,4) else 0 for i,q in enumerate(sums(a,b)))
        need(road in paths or d<sum(road))
        roads['both_raw_unit_cost_'+str(direct)]+=1
        roads['two_site_route_minimal']+=road in paths
        roads['cheaper_than_raw_clear']+=d<direct
        roads['alternative_shortest']+=any(p!=road for p in paths)
        roads['one_on_each_strand_possible']+=any(sum(p)==2 and max(p)==1 and
            max(a[0],b[0])==3 and any(
                (a[0]>=WIDTH[u] and b[0]>=WIDTH[v]) or (b[0]>=WIDTH[u] and a[0]>=WIDTH[v])
                for u,v in combinations([i for i,x in enumerate(p) if x],2)) for p in paths)
        for p in paths:
            roads['minimal_sites_'+'_'.join(str(k) for k,n in zip(LOCI,p) if n)]+=1
    need(counts['targets']['pairs']==137)
    combos=Counter()
    close=Counter()
    for i,j in combinations(range(512),2):
        near=adjacent(positions[i],positions[j])
        for a,b in product(agents[i],agents[j]):
            pair=(a,b) if a<=b else (b,a)
            combos[pair]+=1
            if near:
                close[pair]+=1
    for k,data in [('all_crosses',combos),('adjacent',close)]:
        for (a,b),n in data.items():
            tally(counts[k],a,b,n)
    need(counts['all_crosses']['pairs']==512*511*2)
    estimate=defaultdict(Fraction)
    seen=set()
    for r in read(out/'births.csv'):
        a,b=decode(r['left']),decode(r['right'])
        need(a<=b and (a,b) not in seen and (a,b) in combos)
        seen.add((a,b))
        available,actual=int(r['available']),int(r['realized'])
        need(0<=actual<=available and available>0)
        p=point_probs(a,b)
        for k,n,den in [('realized',actual,1),('available',available,4)]:
            tally(counts[k],a,b,n)
            estimate[k]+=p*n/den
            estimate[k+'_positive_existing_vote']+=p*n*(vote(a,b)>0)/den
            estimate[k+'_positive_opportunities']+=Fraction(n*bool(p),den)
    need(counts['realized']['pairs']==39812 and counts['available']['pairs']==4*39812)
    result={'fork_and_crosses':counts,'routes_in_targets':roads,
            'conditional_expected_offspring':{k:float(v) for k,v in estimate.items()}}
    path=out/'results.json'
    if record and not path.exists():
        path.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    need(result==json.loads(path.read_text()),'summary drift')
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--inputs',type=Path,nargs=2,metavar=('MAIN','ALT'))
    a=p.parse_args()
    if a.inputs:
        x,y=a.inputs
        extract(x/'frame.entry',x/'frame.pairs',y/'frame.pairs',a.data)
    report(a.data,bool(a.inputs))
