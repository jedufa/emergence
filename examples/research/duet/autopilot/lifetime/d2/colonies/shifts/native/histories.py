"""Look for paired return histories and export two prespecified intact paths."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
from . import audit as a, native as w

n,check=w.n,w.check
BODY=2
LEVELS=('readings','features','body')


def context(run,k):
    steps,states=run[:2]
    d=steps[k]
    check(steps[k-1]['cue']==0 and d['cue']!=0,'wrong return')
    before=states[k-1][1]
    recent=tuple((v['cue'],v['after']>v['before']) for v in steps[k-2:k])
    simple=(before%2,recent,d['cue'])
    # Include the uncompensated energy bin used in the score reconstruction.
    bins=(d['features'],d['before']//8)
    body=tuple(d[i] for i in ('age','uid','site','before','health','stock','terrain','fee','hidden'))
    return (simple,bins,body),before//2,d['action']==5,bool(d['good'])


def compare(records,i,gap,group,witnesses):
    for (left,x),(right,y) in combinations(records,2):
        fields,mode,eat,good=x
        other,mode2,eat2,good2=y
        for level,p,q in zip(LEVELS,fields,other,strict=True):
            if p!=q:
                break
            c=group[level]
            c['pairs']+=1
            c['different_mode']+=mode!=mode2
            c['different_action']+=eat!=eat2
            c['different_quality']+=good!=good2
            if eat!=eat2:
                right_count=(eat==good)+(eat2==good2)
                c[('both_wrong','split','both_correct')[right_count]]+=1
                if right_count==2:
                    witnesses.setdefault(level,dict(body=i,gap=gap,starts=[left,right],
                        preference=2*fields[0][0]-1,recent=fields[0][1],cue=fields[0][2],
                        modes=[mode,mode2],gather=[eat,eat2]))


def decision(d):
    return dict(action='gather' if d['action']==5 else 'rest',
                correct=d['action']==5*d['good'] if d['cue'] else None,
                delta=d['after']-d['before'])


def timeline(full,tape,edits):
    steps,states=full[:2]
    result=[]
    for k,(d,s) in enumerate(zip(steps,states,strict=True)):
        gap,pos,cue,paying,mode,_=tape[k]
        v=dict(tick=k+1,gap=gap,offset=pos,cue=cue,paying=paying,mode=mode,
               preference=2*(s[1]%2)-1,belief=s[1]//2,**decision(d),
               energy=d['after'],health=d['remaining'],alive=bool(d['alive']),
               preference_after=2*(s[-1]%2)-1,belief_after=s[-1]//2)
        if gap and pos==0:
            v['edit']=decision(edits[gap])
        result.append(v)
    return result


def review(work):
    meta,archives=n.archives(work,w.receipt)
    saved=json.loads((w.HERE/'results.json').read_bytes())
    check(saved['receipt']==meta,'wrong transcripts')
    refs=[json.loads(line) for line in (n.base.ref.HERE/'data/8.jsonl').read_bytes().splitlines()]
    person=refs[BODY]['person']
    chart=dict(body=BODY,schedule='fixed',initial_sign=-1,initial_age=person['age'],
               initial_energy=person['energy'],initial_health=person['health'],runs=[])
    panels={s:dict(counts={k:Counter() for k in LEVELS},example={}) for s in w.SCHEDULES}
    for i,(archive,ref) in enumerate(zip(archives,refs,strict=True)):
        events,replay=a.physical.decoder(archive,(work/f'{i}.trace').read_bytes(),ref,'trial 0 -1 0 0 0')
        for q,schedule in enumerate(w.SCHEDULES):
            by_gap=[[] for _ in range(12)]
            for sign,mode in w.CONDITIONS:
                tape=list(w.tape(archive['seed'],schedule,sign,mode))
                for j,arm in enumerate(w.ARMS):
                    check(next(events)==f'trial {q} {sign} {mode} {j} 0','trial order')
                    run=a.trial(events,replay,tape,arm,0)
                    if arm=='full':
                        full=run
                edits={}
                for gap in range(1,13):
                    check(next(events)==f'trial {q} {sign} {mode} 0 {gap}','probe order')
                    other=a.trial(events,replay,tape,'full',gap)
                    c,_=a.contrast(full,other,tape,gap)
                    if c['matched']:
                        k=len(other[0])-1
                        by_gap[gap-1].append(((sign,mode),context(full,k)))
                        edits[gap]=other[0][-1]
                if (i,schedule,sign)==(BODY,'fixed',-1):
                    chart['runs'].append(dict(initial_mode=mode,steps=timeline(full,tape,edits)))
            for gap,records in enumerate(by_gap,1):
                group=panels[schedule]
                compare(records,i,gap,group['counts'],group['example'])
        check(next(events,None) is None,'unread trace')
    return dict(plan=w.digest((w.HERE/'HISTORIES.md').read_bytes()),panels=panels),chart


if __name__=='__main__':
    folder=n.base.private(Path(sys.argv[1]))
    for name,obj in zip(('histories','timeline'),review(folder),strict=True):
        n.base.write(folder/f'{name}.json',(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode())
