"""Reconstruct scores, choices, energy and physiology from the two native builds."""
from collections import Counter
import json
from pathlib import Path
import sys
from . import native as n, experiment as x
from ..interrupt import audit as previous
from ...living import measure

e,check=n.e,n.check


def decoder(archive,raw,ref,header):
    lines=n.base.verify(raw,archive)
    start=lines.index(header)
    prefix=measure.parse(lines[:start],archive)
    check(prefix['person']==ref['person'] and prefix['fixtures']==ref['fixtures'] and
          not prefix['steps'] and not prefix['paths'],'calibration')
    person=prefix['person']
    e.fixtures(prefix['fixtures'],person)
    sides,width,_,_,_,gain=e.late.p.decode(archive['capture'])
    offsets=e.late.p.OFFSETS
    genes=[sum(side[i] for side in sides if i<len(side)) for i in range(offsets[width])]
    for k in offsets[:width]:
        genes[k+2:k+9]=[0]*7
    events=iter(lines[start:])
    hazard={}

    def replay(steps):
        def callback(code,state,cue,good,eat):
            t=len(steps)
            tag,*words=next(events).split()
            check(tag=='step','step expected')
            d=e.unpack(list(map(int,words)),width)
            check((d['tick'],d['uid'],d['age'],d['site'],d['stock'],d['cue'],d['good'])==
                  (e.ENTRY+t,person['uid'],person['age']+t,person['site'],8,cue,int(good)),
                  'identity, schedule or stock')
            prior=steps[-1] if steps else dict(after=person['energy'],remaining=person['health'],
                                             updated=person['hidden'])
            check((d['before'],d['health'],d['hidden'])==
                  (prior['after'],prior['remaining'],prior['updated']),'body discontinuity')
            predicted=previous.policy(code&63,state)
            e.validate_step(d,dict(person,policy=predicted),genes,gain)
            check(d['action']==5*eat and d['scores'].count(max(d['scores']))==1,'wrong choice')
            fixed=(d['remaining'],d['fee'],d['terrain'])
            check(hazard.setdefault(t,fixed)==fixed,'different hazard')
            steps.append(d)
            return d['after']-d['before'],bool(d['alive'])
        return callback

    return events,replay


def read_body(archive,raw,ref):
    events,replay=decoder(archive,raw,ref,'trial 4 0 -1 0')
    counts={}
    for i,genome in n.subjects():
        for f,name in enumerate(x.SCHEDULES):
            tape=list(x.offers(i,name))
            first=next(j+1 for j,t in enumerate(tape) if t[-1])
            for sign in x.SIGNS:
                trials={}
                for j,arm in enumerate(x.ARMS):
                    check(next(events)==f'trial {i} {f} {sign} {j}','trial order')
                    steps=trials[arm]=[]
                    r=x.lifetime(genome,arm,sign,tape,replay(steps))
                    r['health_death']=int(steps[-1]['remaining']<=0)
                    r['energy_death']=int(steps[-1]['after']<=0)
                    r['upkeep']=sum(d['fee'] for d in steps)
                    counts[i,name,sign,arm]=r
                intact,clear=trials['full'],trials['clear']
                check(intact==trials['sham'],'failed restoration')
                check(intact[:first]==clear[:first],'premature erasure')
                if len(intact)>first:
                    left,right=intact[first],clear[first]
                    check(all(left[k]==right[k] for k in ('uid','age','site','features','hidden',
                        'before','health','cue','good')),'unmatched probes')
                    r=counts[i,name,sign,'full']
                    r['first_matched']=1
                    r['first_changed']=int(left['action']!=right['action'])
                    r['first_helped']=int(left['action']==5*left['good'])-int(right['action']==5*right['good'])
    check(next(events,None) is None,'unread events')
    return counts


def report(work):
    meta,archives=n.archives(work)
    prior=[json.loads(line) for line in (n.base.ref.HERE/'data/8.jsonl').read_bytes().splitlines()]
    bodies=[read_body(a,(work/f'{i}.trace').read_bytes(),r)
            for i,(a,r) in enumerate(zip(archives,prior,strict=True))]
    data,totals={},{}
    for i,g in n.subjects():
        tests={}
        for name in x.SCHEDULES:
            arm_counts=tests[name]={}
            for arm in x.ARMS:
                c=arm_counts[arm]=Counter()
                for body in bodies:
                    for sign in x.SIGNS:
                        c.update(body[i,name,sign,arm])
                totals.setdefault(name,{}).setdefault(arm,Counter()).update(c)
        data[str(i)]=dict(imposed=x.passed(g),voluntary=x.qualifies(g,tests),arms=tests)
    return dict(receipt=meta,totals=totals,draws=data)


if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),indent=2,sort_keys=True))
