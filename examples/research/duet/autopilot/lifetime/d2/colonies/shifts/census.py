"""Audit all population snapshots and count unselected resident and whole-pool hits."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path
from .archive import probe as p
from .generate import HERE, START, END

COUNTS='born died replaced choices gaps flips edits upper bad takes'.split()
KEYS=['id','rate','active','cut','tick','live',*COUNTS,'rank']
CUTS=(4096,16384,65536)


def check(ok,why):
    if not ok:
        raise ValueError(why)


def paired(wins,losses,total):
    n=wins+losses
    check(0<=n<=total,'bad comparison')
    p=min(1.,2*sum(comb(n,i) for i in range(min(wins,losses)+1))/(1<<n))
    return dict(wins=wins,losses=losses,ties=total-n,p=p)


def compare(a,b,total):
    return paired(len(a-b),len(b-a),total)


def decode(line):
    values=line.split()
    r=dict(zip(KEYS,map(int,values[:len(KEYS)]),strict=True))
    draw=int(values[len(KEYS)],16)
    hist={}
    for token in values[len(KEYS)+1:]:
        g,n=token.split(',')
        g,n=int(g,16),int(n)
        check(g not in hist and n>0 and 0<=g<1<<60,'resident range')
        check(all((g>>i)&7 not in (2,5) for i in range(0,12,3)),'invalid row')
        hist[g]=n
    live=r['live']
    check(0<=live<=256 and live==sum(hist.values())==256+r['born']-r['died']-r['replaced'],
          'population balance')
    check((draw in hist and 0<=r['rank']<live) if live else (r['rank']==-1 and draw==0),
          'uniform draw absent')
    check(0<r['tick']<=r['cut'] and (not live or r['tick']==r['cut']),'cutoff')
    check(0<=r['flips']<=r['gaps']<=r['choices']<=256*r['tick'] and
          0<=r['bad']<=r['takes']<=r['choices'] and 0<=r['edits']<=r['born'] and
          0<=r['upper']<=r['choices'],'counters')
    check((r['rate'] or r['flips']==0) and (r['active'] or r['upper']==0),'masked leak')
    return dict(r,draw=draw if live else None,hist=hist)


def read(folder,ids=range(START,END),cases=None,cuts=CUTS):
    cases=cases or list(product((0,1,8),(0,1)))
    rows={}
    digest=sha256()
    for path in sorted(folder.glob('*.txt')):
        raw=path.read_bytes()
        digest.update(raw)
        for line in raw.splitlines():
            r=decode(line.decode('ascii'))
            key=tuple(r[k] for k in ('id','rate','active','cut'))
            check(key not in rows,'duplicate assignment')
            rows[key]=r
    check(set(rows)=={(i,q,e,c) for i in ids for q,e in cases for c in cuts},'assignment loss')
    for i,(q,e) in product(ids,cases):
        for a,b in zip(cuts,cuts[1:]):
            x,y=rows[i,q,e,a],rows[i,q,e,b]
            for k in ['tick',*COUNTS]:
                check(x[k]<=y[k] and (x['live'] or x[k]==y[k]),'progress drift')
    return rows,digest.hexdigest()


@lru_cache(maxsize=131072)
def stage(g,active):
    if not active or sorted((g>>j)&7 for j in range(0,12,3))!=[1,1,4,4]:
        return 0
    if not p.candidate(g,active):
        return 1
    return 3 if p.passes(g,active) else 2


def arm(samples):
    counts=Counter()
    pools=Counter()
    individuals=Counter()
    hist=Counter()
    levels=Counter()
    qualifying={}
    chosen=[]
    for r in samples:
        counts.update({k:r[k] for k in ['live',*COUNTS]})
        bins=Counter()
        for g,n in r['hist'].items():
            s=stage(g,r['active'])
            bins[s]+=n
            if s==3:
                qualifying.setdefault(r['id'],{})[format(g,'x')]=n
        for level in range(1,4):
            amount=sum(n for s,n in bins.items() if s>=level)
            pools[level]+=int(amount>0)
            individuals[level]+=amount
        if not r['live']:
            continue
        scores=p.assess(r['draw'],r['active'])
        hist[scores['paired']]+=1
        check(scores['passes']==int(stage(r['draw'],r['active'])==3),'filter false negative')
        for k in p.STAGES:
            levels[k]+=int(scores[k]==8)
        if scores['passes']:
            chosen.append(r['id'])
    check(sum(individuals.values())<=3*counts['live'],'resident totals')
    return dict(assigned=len(samples),occupied=sum(hist.values()),totals=dict(counts),
                uniform_full_pairs=dict(hist),uniform_stage_all=dict(levels),
                any_pool_at_least=dict(pools),residents_at_least=dict(individuals),
                passing_draws=chosen,passing_residents=qualifying)


def summarize(rows,ids,keys,cuts):
    return {f'{q}_{e}_{t}':arm([rows[i,q,e,t] for i in ids]) for (q,e),t in product(keys,cuts)}


def report(folder):
    rows,digest=read(folder)
    ids=range(START,END)
    groups=summarize(rows,ids,list(product((0,1,8),(0,1))),CUTS)
    def contrast(x,y,k):
        a,b=[set(groups[case+'_65536'][k]) for case in (x,y)]
        c=compare(a,b,len(ids))
        c['adjusted_p']=min(1.,2*c['p'])
        return c
    report={}
    for k in ['passing_draws','passing_residents']:
        report[k]={case:contrast('1_1',case,k) for case in ('1_0','8_1')}
    for q in (0,1,8):
        diffs=[rows[i,q,1,65536]['born']-rows[i,q,0,65536]['born'] for i in ids]
        report['births_'+str(q)]=dict(paired(sum(x>0 for x in diffs),sum(x<0 for x in diffs),len(ids)),
                                      net=sum(diffs))
    return dict(sha256=digest,groups=groups,comparisons=report)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',nargs='?',type=Path,default=HERE/'ledger')
    print(json.dumps(report(cli.parse_args().folder),indent=2,sort_keys=True))
