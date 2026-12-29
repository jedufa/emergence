"""Actual opportunities and physically admissible comparisons for prior edits."""
from collections import deque
from functools import cache

from .observe import Entry,machine,LENGTHS,contrast,observe,read_events,payment,check


def physical(a,b,limit):
    """Shortest opposing decision with training gaps of at most limit ticks.

    At least one signed offer occurs before each run. Within a feeding
    interval the sign is fixed. At the end of a run it can stay or flip,
    since both outcomes have positive support at every gap. An actor
    cannot know the hidden sign. We allow all signs only in the observer.
    """
    left,right=machine(a),machine(b)
    todo=deque((0,0,s,-1,'',64) for s in (-1,1))
    seen=set()
    # Ignore energy for reachability. Verify each returned witness has
    # positive energy at every earlier prefix in a life starting at 64.
    while todo:
        x,y,sign,run,prefix,energy=todo.popleft()
        key=x,y,sign,run
        if key in seen:
            continue
        seen.add(key)
        if 0<=run<limit:
            u,v=left[x][1],right[y][1]
            if u[0]!=v[0]:
                check(energy>0,'unreachable blank query')
                return prefix+'?.'
            todo.append((u[1],v[1],sign,run+1,prefix+'.',energy+payment(u[0],0,sign)))
        if run>0 and run not in LENGTHS:
            continue
        for pay in ((sign,-sign) if run>0 else (sign,)):
            for cue in (-1,1):
                u,v=left[x][cue+1],right[y][cue+1]
                rest='-+'[cue>0]
                if u[0]!=v[0]:
                    check(energy>0,'check witness survival')
                    return prefix+'?'+rest
                gain=payment(u[0],cue,pay)
                token='ab'[cue>0]
                letter=(token.upper() if gain>0 else token) if u[0] else rest
                dx=u[1+(gain>0)]
                dy=v[1+(gain>0)]
                money=energy+gain if energy>0 else 0
                todo.append((dx,dy,pay,0,prefix+letter,money-64 if money>=128 else money))
    return ''


@cache
def shortest(a,b):
    for limit in (0,*LENGTHS):
        proof=physical(a,b,limit)
        if proof:
            return dict(bound=limit,physical=proof)
    return dict(bound=None,physical='')


def trace(work,pool,nodes,ids):
    groups=read_events(work/f'{pool}.earlier')
    rows=[]
    records=[]
    for line in (work/f'{pool}.precursors').read_text().splitlines():
        terms=[v if k in (4,9) else int(v) for k,v in enumerate(line.split())]
        i=terms[0]
        check(i in ids and nodes[i].label==-1 and terms[9]==nodes[i].code,'non-exact precursor')
        prior=nodes[terms[1]].code
        x=Entry(*terms[:10],prior,0,'-',0,0,0,0)
        effect,events=observe(x,groups[i],keep=True)
        births=[node.born for node in nodes.values() if node.parent==i]
        check(births,'missing continuing child')
        first=effect['first']
        rows.append(dict(pool=pool,id=i,born=x.born,end=x.end,status=x.status,
                         children=x.births,continuing_birth=min(births),
                         before_child=int(bool(first and first<=max(births))),
                         **contrast(prior,x.child),**shortest(prior,x.child),**effect))
        records.extend(dict(pool=pool,**e) for e in events)
    check({r['id'] for r in rows}==ids,'missing precursors')
    return rows,records
