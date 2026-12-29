"""Recount all assigned pools and project simultaneous paired contrasts."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import NormalDist

from .generate import COUNT, START

HERE = Path(__file__).resolve().parent
ARMS = {'plain_fixed':(0,0),'plain':(0,1),'random_fixed':(1,0),'random':(1,1),
        'isolated':(2,1),'triples':(3,1),'mixed':(4,1)}
PAIRS = [('random','random_fixed'),('random','plain'),
         ('triples','isolated'),('mixed','triples')]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def passes(g):
    if g<0:
        return False
    for good, start in itertools.product((-1,1), repeat=2):
        state = 0
        for step, cue in enumerate([start,-start,0,0,0,0,0],1):
            index = 3*state+1+cue
            state = (g>>(6+2*index+int(cue==good)))&1
            if step in (4,7):
                for offer in (-1,1):
                    if ((g>>(3*state+1+offer))&1) != (offer==good):
                        return False
    return True


def wilson(x, n):
    z = NormalDist().inv_cdf(.975)
    centre = x+z*z/2
    radius = z*math.sqrt(x*(1-x/n)+z*z/4)
    return [max(0.,(centre-radius)/(n+z*z)), min(1.,(centre+radius)/(n+z*z))]


def lower(x, n, tail):
    if not x:
        return 0.
    lo, hi = 0., 1.
    terms = [math.comb(n,k) for k in range(x,n+1)]
    for _ in range(60):
        p = (lo+hi)/2
        greater = math.fsum(c*p**k*(1-p)**(n-k) for k,c in enumerate(terms,x))
        if greater < tail:
            lo = p
        else:
            hi = p
    return lo


def exact(x,n):
    tail = .05 / (2*len(PAIRS)*2)
    return lower(x,n,tail), 1-lower(n-x,n,tail)


def contrast(left, right):
    check(len(left)==len(right)>0,'paired sizes')
    wins = sum(a>b for a,b in zip(left,right))
    losses = sum(a<b for a,b in zip(left,right))
    n, d = len(left), wins+losses
    p = min(1.,2*sum(math.comb(d,k) for k in range(min(wins,losses)+1))/(2**d))
    x, y = exact(wins,n), exact(losses,n)
    return dict(wins=wins, losses=losses, both=sum(a and b for a,b in zip(left,right)),
                neither=sum(not (a or b) for a,b in zip(left,right)), prediction=wins>losses,
                difference=(wins-losses)/n, simultaneous95=[x[0]-y[1],x[1]-y[0]],
                exact_sign=p, adjusted=min(1.,len(PAIRS)*p))


def load(path):
    records = {arm:[] for arm in ARMS}
    with path.open(newline='') as source:
        rows = list(csv.DictReader(source))
    check(len(rows)==COUNT*len(ARMS),'pool coverage')
    stream = iter(rows)
    for i in range(START,START+COUNT):
        found = set()
        for arm, (gap, mutation) in ARMS.items():
            r = {key:int(v) for key,v in next(stream).items()}
            check((r['id'],r['gap'],r['mutate'])==(i,gap,mutation),'assignment mismatch')
            found.add(r['initial'])
            n, t, b = r['live'], r['ticks'], r['births']
            check(0<=r['initial']<=256 and 0<=r['carriers']<=n<=256 and
                  n==256+b-r['deaths']-r['displaced'], 'population accounting')
            check(1<=t<=4096 and (t==4096 or n==0) and
                  t<=r['offers']+r['blanks']<=256*t and r['offers']>=256 and
                  r['blanks']>=0 and (gap or r['blanks']==0), 'clock')
            check(0<=r['crossings']<=r['accepted']<=r['proposals']<=b*mutation and
                  (1<=r['first_tick']<=t if r['crossings'] else r['first_tick']==-1),
                  'mutations')
            g, f = r['draw'], r['founder']
            if n:
                check(all(0<=x<2**18 and x%8 not in (2,5) and (x//8)%8 not in (2,5)
                          for x in (g,f)),'genotype')
                check((not passes(g) or r['carriers']>0) and (passes(g) or r['carriers']<n)
                      and (passes(f)==(r['first_generation']==0))
                      and (not passes(f) or r['initial']>0)
                      and (mutation or (g==f and r['edits']==0)), 'endpoint')
                if passes(g):
                    check(0<=r['first_generation']<=r['generation'],'ancestry')
                if r['first_generation']>0:
                    a, z = r['prior'],r['acquired']
                    check(a>=0 and z>=0 and not passes(a) and passes(z) and
                          (a^z).bit_count()==1 and r['crossings']>0,'first passing edit')
            else:
                check(all(r[k]==-1 for k in ('draw','founder','generation','edits',
                      'first_generation','prior','acquired','reversions')), 'extinct draw')
            records[arm].append(r)
        check(len(found)==1,'unequal initial counts')
    return records


def report(path):
    records = load(path)
    hits = {k:[passes(r['draw']) for r in rows] for k,rows in records.items()}
    zero = [i for i,r in enumerate(records['random']) if r['initial']==0]
    arms = {}
    for k, rows in records.items():
        end = sum(r['live']>0 for r in rows)
        x = sum(hits[k])
        selected = [r for r in rows if passes(r['draw'])]
        totals = {field:sum(r[field] for r in rows)
                  for field in ('births','offers','blanks','crossings')}
        arms[k] = dict(passing=x, misses=end-x, extinct=COUNT-end, carrier_pools=sum(
                       r['carriers']>0 for r in rows), rate=x/COUNT, wilson95=wilson(x,COUNT),
                       zero_passing=sum(hits[k][i] for i in zero),
                       zero_occupied=sum(records[k][i]['live']>0 for i in zero),
                       distinct_passing_draws=len({r['draw'] for r in selected}),
                       drawn_line_first_pass_after_birth=sum(r['first_generation']>0 for r in selected),
                       drawn_lines_with_reversions=sum(r['reversions']>0 for r in selected),
                       distinct_first_passing_tables_from_zero=len(
                           {r['acquired'] for r in selected if not r['initial']}), **totals)
    contrasts = {a+'_vs_'+b:contrast(hits[a],hits[b]) for a,b in PAIRS}
    return dict(pools=COUNT, initially_without_passer=len(zero), arms=arms, contrasts=contrasts,
                novel_prediction=arms['random']['zero_passing']>0,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pools',type=Path,nargs='?',default=HERE/'pools.csv')
    args = p.parse_args()
    print(json.dumps(report(args.pools), indent=2, sort_keys=True))
