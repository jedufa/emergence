"""Recount all residents of the matched exposure experiment without rerunning selection."""
import json
from itertools import product
from pathlib import Path
from . import run as r
from .. import experiment as x

SEEDS=range(5000000,5000512)
ALL=(1,2,3,4,5)


def universal(g,mask,initial):
    # Independent closure. From each immediately post-food pair of states,
    # walk a nonempty blank run until repetition without a length cap.
    waiting={(0,initial)}
    done=set()
    while waiting:
        s,t=waiting.pop()
        if (s,t) in done:
            continue
        done.add((s,t))
        for cue,good in product((-1,1),(False,True)):
            take,u=r.step(g,mask,s,cue,good)
            if take!=(cue==t):
                return False
            v=-t if (take and not good) else t
            waiting.add((u,v))
            visited=set()
            while u not in visited:
                visited.add(u)
                eat,u=r.step(g,mask,u,0,False)
                if eat:
                    return False
                waiting.add((u,-v))
    return True


def read(folder,mode):
    if folder:
        raw=(folder/(mode+'.txt')).read_bytes()
    else:
        raw=b''.join((r.HERE/mode/f'{j}.txt').read_bytes() for j in range(4))
    records={}
    for line in raw.splitlines():
        i,m,c,t,b,d,disp,n,extra,pop,idx,*gs=map(int,line.split())
        key=i,m,c
        x.check(key not in records and len(gs)==pop==256+b-d-disp and 0<=pop<=256,'invalid census')
        x.check((t==c or not pop) and t<=c and 0<=extra<=n<=256*t and (m or not extra),'tick record')
        x.check(0<=idx<pop if pop else idx==-1,'bad draw')
        g=gs[idx] if pop else -1
        exact={u for u in set(gs) if r.orientation(u,m,ALL)}
        for u in exact:
            x.check(universal(u,3 if m else 1,r.orientation(u,m,ALL)),'unseen length failed')
        training=(2,4) if mode=='even' else (1,2,4,5)
        records[key]=dict(live=pop, births=b, decisions=n, draw=g,
                          training=sum(bool(r.orientation(u,m,training)) for u in gs),
                          carriers=sum(u in exact for u in gs),draw_hit=g in exact)
    x.check(set(records)==set(product(SEEDS,(0,1),r.CUTS)),'missing population')
    return r.sha256(raw).hexdigest(),records


def report(folder=None):
    out={}
    end={}
    for mode in ('even','mixed'):
        digest,rows=read(folder,mode)
        info=out[mode]={'sha256':digest}
        for c in r.CUTS:
            stage=info[str(c)]={}
            for m,name in enumerate(('masked','active')):
                panel={i:rows[i,m,c] for i in SEEDS}
                hits={i for i,a in panel.items() if a['carriers']}
                draws={i:a['draw'] for i,a in panel.items() if a['draw_hit']}
                stage[name]=dict(draws=draws,assigned=len(panel),occupied=sum(bool(a['live']) for a in panel.values()),
                    carriers_present=len(hits),trained_present=sum(bool(a['training']) for a in panel.values()),
                    totals={k:sum(a[k] for a in panel.values()) for k in ('carriers','training','births','live','decisions')})
                x.check(m or not hits,'unexpected masked controller')
                if m and c==r.CUTS[-1]:
                    end[mode]=hits
    wins=x.compare(end['mixed'],end['even'])
    wins.update(ties=len(SEEDS)-len(end['mixed']^end['even']))
    out['carrier_comparison']=wins
    return out


if __name__=='__main__':
    import sys
    print(json.dumps(report(Path(sys.argv[1]) if len(sys.argv)>1 else None),indent=2,sort_keys=True))
