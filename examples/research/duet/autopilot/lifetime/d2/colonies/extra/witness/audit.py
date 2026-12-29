"""Reconstruct the physical trials of one selected four-state table."""
from collections import Counter
import json
from pathlib import Path
import sys
from . import native as w
from ... import audit as a
from .. import run as r

n,x=w.n,w.x


def two_readings(recent):
    # Reuse the rises actually observed. A hypothetical gain at rest
    # would leak the hidden payoff of an offer the cell never sampled.
    state=0
    for b,rise in recent:
        state=(w.DRAW>>(12+4*(3*state+1+b)+2*int(rise)))&3
    return state


def trial(arm,initial,tape,decode):
    c=Counter(copies=1)
    steps=[]
    read=decode(steps)
    recent=[]
    pref=-1
    state=0
    after_gap=False
    for phase,pos,cue,flip,end in tape:
        if arm=='two':
            state=two_readings(recent)
        if arm in ('hold','once','toggle'):
            row=4 if pref==1 else 1
        else:
            row=(w.DRAW>>(3*state))&7
        eat=(row>>(1+cue))&1
        good=cue==(-initial if flip else initial)
        delta,alive=read(row,0,cue,good,eat)
        c['net']+=delta
        c['ticks']+=1
        if cue:
            c[f'live{phase}']+=1
            c[f'hit{phase}']+=eat==good
            if pos>=8:
                c[f'late{phase}']+=eat==good
            if pos==8:
                c['resume']+=1
                c['right']+=eat==good
        if not alive:
            c['deaths']+=1
            c['health_losses']+=steps[-1]['remaining']<=0
            break
        if arm in ('hold','once','toggle'):
            if cue and eat:
                pref=cue if delta>0 else -cue
            if not cue and (arm=='toggle' or (arm=='once' and not after_gap)):
                pref=-pref
        else:
            x.check(eat==r.step(w.DRAW,3,state,cue,good)[0],'action mismatch')
            x.check((delta>0)==bool(eat and good),'unexpected feedback')
            state=r.step(w.DRAW,3,state,cue,good)[1]
            if end and arm=='clear':
                state=0
        recent=(recent+[(cue,delta>0)])[-2:]
        after_gap=not cue
    return steps,c


def report(work):
    meta,archives=n.archives(work,w.receipt)
    refs=[json.loads(line) for line in (n.base.ref.HERE/'data/8.jsonl').read_bytes().splitlines()]
    result={}
    for i,(archive,ref) in enumerate(zip(archives,refs,strict=True)):
        events,replay=a.decoder(archive,(work/f'{i}.trace').read_bytes(),ref,'trial 3 0 -1 0')
        for gap in w.GAPS:
            for flips in range(2):
                out=result.setdefault(f'{gap}_{flips}',{arm:Counter() for arm in w.ARMS})
                tape=list(w.schedule(archive['seed'],gap,flips))
                for sign in x.SIGNS:
                    paths={}
                    for j,arm in enumerate(w.ARMS):
                        x.check(next(events)==f'trial {gap} {flips} {sign} {j}','trial order')
                        paths[arm],counts=trial(arm,sign,tape,replay)
                        out[arm].update(counts)
                    full,clear=paths['full'],paths['clear']
                    x.check(paths['sham']==paths['once']==full,'restoration or rival mismatch')
                    x.check(paths['toggle']==(full if gap%2 else paths['hold']),'parity mismatch')
                    first=8+gap
                    x.check(full[:first]==clear[:first],'early erasure')
                    if len(full)>first:
                        p,q=full[first],clear[first]
                        x.check(all(p[k]==q[k] for k in ('uid','age','site','features','hidden',
                                 'before','health','cue','good')),'erasure contexts')
                        out['full']['matched']+=1
                        out['full']['changed']+=p['action']!=q['action']
                        out['full']['net_first_correct']+=int(p['action']==5*p['good'])-int(q['action']==5*q['good'])
        x.check(next(events,None) is None,'unread events')
    return dict(receipt=meta,results=result)


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),indent=2,sort_keys=True))
