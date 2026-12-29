"""Offline behavior with a complete check of reachable product states."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys
from .. import experiment as x

HERE=Path(__file__).resolve().parent
SEEDS=range(4000000,4000512)
CUTS=(4096,16384,65536)


def step(g,mask,state,cue,good):
    index=3*state+1+cue
    eat=(g>>index)&1
    return eat,(g>>(12+4*index+2*int(eat and good)))&mask


def match(g,mask,initial,gaps):
    """From a signed offer, follow every possible next block and compare actions."""
    todo=[(0,initial)]
    seen=set()
    while todo:
        state,target=todo.pop()
        if (state,target) in seen:
            continue
        seen.add((state,target))
        for cue,good in product(x.SIGNS,(False,True)):
            eat,s=step(g,mask,state,cue,good)
            if eat!=(cue==target):
                return False
            t=-target if eat and not good else target
            todo.append((s,t))
            for length in gaps:
                q=s
                for _ in range(length):
                    eat,q=step(g,mask,q,0,False)
                    if eat:
                        return False
                todo.append((q,-t))
    return True


@lru_cache(maxsize=131072)
def orientation(g,active,gaps=(2,4)):
    if g<0:
        return 0
    x.check(g<1<<60 and all(((g>>(3*k))&7) not in (2,5) for k in range(4)),'invalid genome')
    hits=[t for t in x.SIGNS if match(g,3 if active else 1,t,gaps)]
    x.check(len(hits)<=1,'ambiguous')
    return hits[0] if hits else 0


def control():
    # 0/1 after signed food, 2/3 inside a pause. The upper bit prevents a second flip.
    g=12+64*12
    for s,cue,rise in product(range(4),(-1,0,1),(0,1)):
        i=3*s+1+cue
        if cue==0:
            dest=s if s>=2 else 2+(1-s)
        else:
            dest=(s&1)^int(((g>>i)&1) and not rise)
        g|=dest<<(12+4*i+2*rise)
    return g


def report(path):
    rows={}
    for line in path.read_text().splitlines():
        i,m,c,t,b,d,disp,n,extra,pop,idx,*gs=map(int,line.split())
        key=i,m,c
        x.check(key not in rows and len(gs)==pop==256+b-d-disp and 0<=pop<=256,'invalid census')
        x.check((t==c or not pop) and t<=c and 0<=extra<=n<=256*t and (m or not extra),'tick record')
        x.check(0<=idx<pop if pop else idx==-1,'invalid draw')
        g=gs[idx] if pop else -1
        hits=[q for q in gs if orientation(q,m)]
        rows[key]=dict(ticks=t,births=b,live=pop,decisions=n,using_high=extra,
            carriers=len(hits),draw=g,passed=bool(orientation(g,m)),
            transfer=sum(bool(orientation(q,m,(1,2,3,4,5))) for q in hits),
            draw_transfer=bool(orientation(g,m,(1,2,3,4,5))))
    x.check(set(rows)==set(product(SEEDS,(0,1),CUTS)),'missing population')
    out={'ledger_sha256':sha256(path.read_bytes()).hexdigest()}
    for c in CUTS:
        group=out[str(c)]={}
        for m in (0,1):
            a=[rows[i,m,c] for i in SEEDS]
            group['active' if m else 'masked']=dict(
                total={k:sum(r[k] for r in a) for k in ('births','live','decisions','using_high','carriers','transfer')},
                occupied=sum(bool(r['live']) for r in a),
                carriers_present=sum(bool(r['carriers']) for r in a),
                transferable_present=sum(bool(r['transfer']) for r in a),
                draws={i:rows[i,m,c]['draw'] for i in SEEDS if rows[i,m,c]['passed']},
                transferable_draws=[i for i in SEEDS if rows[i,m,c]['draw_transfer']])
        for k in ('births','live','ticks'):
            changes=[rows[i,1,c][k]-rows[i,0,c][k] for i in SEEDS]
            group[k]=dict(wins=sum(w>0 for w in changes),losses=sum(w<0 for w in changes),
                          ties=changes.count(0),net=sum(changes))
        group['occupancy']=dict(active_only=sum(rows[i,1,c]['live']>0==rows[i,0,c]['live'] for i in SEEDS),
                                masked_only=sum(rows[i,0,c]['live']>0==rows[i,1,c]['live'] for i in SEEDS))
    return out


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'residents.txt'),
                     indent=2,sort_keys=True))
