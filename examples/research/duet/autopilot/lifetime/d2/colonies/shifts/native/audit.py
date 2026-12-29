"""Reconstruct scores, feedback, private-state changes and causal contrasts."""
from collections import Counter
import json
from pathlib import Path
import sys
from examples.research.duet.autopilot.lifetime.d2.colonies import audit as physical
from . import native as w

n,check=w.n,w.check
RIVALS=('two','clear','hold_neg','hold_pos','switch_neg','switch_pos','scrambled')
MATCH='tick uid age site stock features hidden health before fee terrain cue good'.split()
LIFE='body initial_sign initial_mode ticks final_energy final_health net cause returns signed pokes'.split()


def truncated(recent):
    # Replay realized feedback even where the reset controller would have rested.
    # This can access off-policy transition cells. Preserve the actual genome there.
    s=0
    for cue,rise in recent:
        s=(w.DRAW>>(12+4*(3*s+1+cue)+2*int(rise)))&3
    return s


def update(arm,s,cue,ate,rise,recent):
    if arm=='two':
        return truncated(recent)
    if not cue:
        if arm=='clear':
            return 0
        change=arm.startswith('switch') or s>=2
        return s^int(change)
    if ate and not rise:
        return s^(1 if arm.startswith(('hold','switch')) else 3)
    return s


def cause(d):
    if d['alive']:
        return 'live'
    return ('E' if d['after']<=0 else '')+('H' if d['remaining']<=0 else '') or 'age'


def trial(events,replay,tape,arm,poke):
    steps=[]
    read=replay(steps)
    recent=[]
    states=[]
    c=Counter(lives=1)
    returns=['.']*12
    signed=[]
    state=int(arm.endswith('_pos'))
    for gap,pos,cue,paying,mode,decoy in tape:
        before=state
        if poke and gap==poke and not cue:
            state^=2
        preferred=2*(state%2)-1
        row=4 if preferred==1 else 1
        eat=cue==preferred
        good=cue==paying
        delta,alive=read(row,0,cue,good,eat)
        check((delta>0)==(eat and good),'rise mismatch')
        supplied=cue==decoy if arm=='scrambled' and eat and cue else delta>0
        recent=(recent+[(cue,delta>0)])[-2:]
        after=update(arm,state,cue,eat,supplied,recent) if alive else state
        audit=(before,state,row,int(delta>0),int(supplied),after)
        check(next(events)=='memory '+' '.join(map(str,audit)),'controller discrepancy')
        states.append(audit)
        c['net']+=delta
        c['ticks']+=1
        c['upkeep']+=steps[-1]['fee']
        c['gathers']+=eat
        c['intake']+=steps[-1]['intake']
        c['harmful']+=eat and not good
        c['deaths']+=not alive
        if not alive:
            c['fatal_'+cause(steps[-1])]+=1
        c['sign_edits']+=(state%2!=after%2)
        c['mode_edits']+=(state//2!=after//2)
        if cue:
            right=eat==good
            c['signed']+=1
            c['correct']+=right
            signed.append('+' if right else '-')
            if not gap:
                c[f'acquisition{pos+1}']+=right
                c['initial_signed']+=1
                if pos==5 and alive:
                    c['initial_sign_learned']+=(2*(after%2)-1==paying)
            elif pos==0:
                c['returns']+=1
                c['hits']+=right
                c[f'hit{gap}']+=right
                c[f'reached{gap}']+=1
                returns[gap-1]=signed[-1]
        elif arm=='full':
            c[f'predicted_mode{gap}']+=state//2==mode
        if arm=='full' and cue and alive and gap:
            if pos==1:
                c[f'both_after_two{gap}']+=after//2==mode and 2*(after%2)-1==paying
                c[f'live_after_two{gap}']+=1
        state=after
        if not alive or (poke and gap==poke and pos==0):
            break
    d=steps[-1]
    check(c['net']==d['after']-steps[0]['before']==c['intake']-c['gathers']-c['upkeep'],
          'physical utility drift')
    return steps,states,c,[len(steps),d['after'],d['remaining'],c['net'],cause(d),
                           ''.join(returns),''.join(signed)]


def contrast(full,edited,tape,gap):
    """Both replays begin at birth of the controller within a historical body."""
    left,ls=full[:2]
    right,rs=edited[:2]
    k=next(i for i,row in enumerate(tape) if row[:2]==(gap,0))
    check(left[:k]==right[:k] and ls[:k-1]==rs[:k-1],'different factual prefixes')
    c=Counter(trials=1,deaths=1-right[-1]['alive'])
    if len(left)<=k:
        check(len(left)==len(right) and not left[-1]['alive'],'lost opportunity')
        return c,'.'
    check(len(right)==k+1 and ls[k-1][0]==rs[k-1][0] and ls[k-1][1]^rs[k-1][1]==2,
          'wrong intervention')
    a,b=left[k],right[k]
    check(all(a[key]==b[key] for key in MATCH),'unmatched physical inputs')
    c['matched']=1
    c['fatal_return']=1-b['alive']
    c['changed']=int(a['action']!=b['action'])
    c['better']=int(a['action']==5*a['good'])-int(b['action']==5*b['good'])
    c['net']=a['after']-b['after']
    return c,('+' if c['better']>0 else '-' if c['better']<0 else '=')


def summary(arms,pokes):
    out={}
    full=arms['full']
    for start in (5,9):
        def hits(c):
            return sum(c[f'hit{j}'] for j in range(start,start+4))
        margin={k:hits(full)-hits(arms[k]) for k in RIVALS}
        out[str(start)]=dict(
            wrong_first=full[f'reached{start}']==16 and full[f'hit{start}']==0,
            above_half=hits(full)-full[f'hit{start}']>24,
            margin_of_64=margin,ten_points=min(margin.values())>=7)
    out['utility_margin']={k:full['net']-arms[k]['net'] for k in RIVALS}
    out['all_positive']=min(out['utility_margin'].values())>0
    out['all_changed']=all(p['matched']==p['changed']>0 for p in pokes)
    return out


def report(work):
    meta,archives=n.archives(work,w.receipt)
    refs=[json.loads(line) for line in (n.base.ref.HERE/'data/8.jsonl').read_bytes().splitlines()]
    out={s:dict(arms={k:Counter() for k in w.ARMS},pokes=[Counter() for _ in range(12)],
                bodies={k:[0]*4 for k in w.ARMS},lives={k:[] for k in w.ARMS})
         for s in w.SCHEDULES}
    for i,(archive,ref) in enumerate(zip(archives,refs,strict=True)):
        events,replay=physical.decoder(archive,(work/f'{i}.trace').read_bytes(),ref,'trial 0 -1 0 0 0')
        for q,schedule in enumerate(w.SCHEDULES):
            data=out[schedule]
            for sign,mode in w.CONDITIONS:
                tape=list(w.tape(archive['seed'],schedule,sign,mode))
                for j,arm in enumerate(w.ARMS):
                    check(next(events)==f'trial {q} {sign} {mode} {j} 0','trial order')
                    run=trial(events,replay,tape,arm,0)
                    if arm=='full':
                        full=run
                    if arm in ('sham','exact'):
                        check(run[:2]==full[:2],'restoration or rival mismatch')
                    data['arms'][arm].update(run[2])
                    data['bodies'][arm][i]+=run[2]['net']
                    data['lives'][arm].append([i,sign,mode,*run[3],''])
                for gap,poke in enumerate(data['pokes'],1):
                    check(next(events)==f'trial {q} {sign} {mode} 0 {gap}','probe order')
                    other=trial(events,replay,tape,'full',gap)
                    c,symbol=contrast(full,other,tape,gap)
                    poke.update(c)
                    data['lives']['full'][-1][-1]+=symbol
        check(next(events,None) is None,'unread trace')
    for data in out.values():
        data['tests']=summary(data['arms'],data['pokes'])
    return dict(receipt=meta,columns=LIFE,results=out)


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),sort_keys=True,separators=(',',':')))
