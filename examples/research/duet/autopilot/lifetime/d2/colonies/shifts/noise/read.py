"""Decode the uninterrupted experiment. Reconcile all energy, mortality and census records."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
from . import generate as g
from .. import census as c
from ..theory import parity

check=c.check
CUTS=(16384,65536,262144,524288)
CASES=list(product((0,1),repeat=2))
IDS=range(g.START,g.END)
FIELDS=('id noise active cut tick start live initial finish born died replaced choices gaps '
        'flips takes bad proposed edits high shocks dropped excess rank').split()


def machine(code,active):
    check(len(code)==56 and all(ch in '01234567' for ch in code) and
          all(ch not in '25' for ch in code[:8]),'genotype')
    z=list(map(int,code))
    m=7 if active else 3
    return tuple(tuple(((z[s]>>k)&1,z[8+6*s+2*k]&m,z[9+6*s+2*k]&m)
                       for k in range(3)) for s in range(8))


def exact(code):
    # All eight states of the comparator are reachable and pairwise distinct.
    if sorted(code[:8])!=list('11114444'):
        return False
    z=list(map(int,code))
    return any(parity.matches(z[:8],z[8:],guess) for guess in range(4))


def branch(line,final=CUTS[-1],*,signed_switches=False,gain=6):
    values=line.split()
    check(values[0]=='b','branch label')
    n=len(FIELDS)
    r=dict(zip(FIELDS,map(int,values[1:1+n]),strict=True))
    check(all(r[k]>=0 for k in FIELDS[:-1]),'negative count')
    a=r['active']
    draw=values[n+1]
    if draw!='-':
        machine(draw,a)
    live=r['live']
    check(0<=live<=256 and live==r['start']+r['born']-r['died']-r['replaced'],'population')
    check((draw!='-' and 0<=r['rank']<live) if live else (draw=='-' and r['rank']==-1),'draw')
    check((not r['start'] and r['tick']==0) or (r['start'] and 0<r['tick']<=r['cut']),'tick')
    check(not live or r['tick']==r['cut'],'premature')
    eligible=r['choices']-r['gaps'] if signed_switches else r['gaps']
    check(r['choices']<=256*r['tick'] and r['flips']<=eligible and r['gaps']<=r['choices'] and
          r['bad']<=r['takes']<=r['choices'] and r['edits']<=r['proposed']<=r['born'] and
          r['shocks']<=r['choices']-r['gaps'] and r['high']<=r['choices'],'counters')
    check(r['initial']+(gain+1)*(r['takes']-r['bad'])-9*r['bad']-r['choices']+
          r['excess']-r['dropped']==r['finish'],'energy')
    check(live<=r['finish']<=127*live and r['start']<=r['initial']<=127*r['start'],'stored')
    check((a or not r['high']) and (r['noise'] or not r['shocks']),'treatment')
    hist={}
    for pair in values[n+2:]:
        code,weight=pair.split(',')
        machine(code,a)
        check(code not in hist and int(weight)>0,'duplicate')
        hist[code]=int(weight)
    if r['cut']==final:
        check(sum(hist.values())==live and (not live or draw in hist),'census')
    else:
        check(not hist,'unexpected histogram')
    return dict(r,draw=None if draw=='-' else draw,hist=hist)


def read(folder,ids=IDS,cases=CASES,cuts=CUTS,*,signed_switches=False,gain=6):
    rows={}
    warm={}
    h=hashlib.sha256()
    for path in sorted(folder.glob('*.txt')):
        raw=path.read_bytes()
        h.update(raw)
        for line in raw.decode('ascii').splitlines():
            if line.startswith('b '):
                r=branch(line,cuts[-1],signed_switches=signed_switches,gain=gain)
                key=r['id'],r['noise'],r['active'],r['cut']
                check(key not in rows,'branch duplication')
                rows[key]=r
            else:
                r=c.decode(line)
                key=r['id'],r['cut']
                check(key not in warm and r['rate']==r['active']==1,'warmup')
                warm[key]=r
    check(set(warm)==set(product(ids,c.CUTS)),'warm coverage')
    check(set(rows)=={(i,q,a,t) for i in ids for q,a in cases for t in cuts},'branch coverage')
    for i in ids:
        first=warm[i,c.CUTS[-1]]
        initial=set()
        for noise,enabled in cases:
            last=None
            for cut in cuts:
                r=rows[i,noise,enabled,cut]
                initial.add(r['initial'])
                check(r['start']==first['live'],'discontinuous')
                if last:
                    for k in ['tick',*FIELDS[9:-1]]:
                        check(last[k]<=r[k] and (last['live'] or last[k]==r[k]),'progress')
                last=r
        check(len(initial)==1,'unequal initial energy')
    return warm,rows,h.hexdigest()


def diff(d):
    return dict(c.paired(sum(v>0 for v in d),sum(v<0 for v in d),len(d)),
                net=sum(d),adjusted_p=min(1.,2*c.paired(sum(v>0 for v in d),
                    sum(v<0 for v in d),len(d))['p']))


def summary(warm,rows,digest,ids=IDS):
    out={}
    effects={}
    for cut in CUTS:
        diffs=[]
        for noise in (0,1):
            for enabled in (0,1):
                group=[rows[i,noise,enabled,cut] for i in ids]
                totals=Counter()
                carriers={}
                for r in group:
                    totals.update({k:r[k] for k in FIELDS[5:-1]})
                    if enabled:
                        num=sum(n for g,n in r['hist'].items() if exact(g))
                        if num:
                            carriers[r['id']]=num
                out[f'{noise}_{enabled}_{cut}']=dict(occupied=sum(bool(r['live']) for r in group),
                    totals=totals,parity_draws=[r['id'] for r in group if enabled and
                                             r['draw'] and exact(r['draw'])],
                    parity_carriers=carriers if cut==CUTS[-1] else None)
            deltas=[rows[i,noise,1,cut]['born']-rows[i,noise,0,cut]['born'] for i in ids]
            diffs.append(deltas)
        effects[cut]=dict(quiet=diff(diffs[0]),noisy=diff(diffs[1]),
                          interaction=diff([a-b for a,b in zip(diffs[1],diffs[0],strict=True)]))
    return dict(sha256=digest,assigned=len(ids),
        occupied_initial=sum(bool(warm[i,c.CUTS[-1]]['live']) for i in ids),arms=out,births=effects)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path,nargs='?',default=g.HERE/'ledger')
    a=cli.parse_args()
    print(json.dumps(summary(*read(a.folder)),sort_keys=True,indent=2))
