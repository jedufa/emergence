"""When did responding once to a run become possible on the surviving lines?"""
from collections import deque
from functools import cache
from types import SimpleNamespace

from .observe import machine,check,contrast


def coalescing(table,skip_all=False):
    """Shortest mismatch with an observer that holds state on omitted blanks.

    Both must rest on every blank. The alternative omits all but the first
    blank of each run, or omits every blank in the gap-sensitivity control.
    Signed gains and losses are arbitrary whenever the actor gathers.
    """
    pending=deque([(0,0,False,False,'')])
    seen=set()
    while pending:
        x,y,started,run,prefix=pending.popleft()
        key=x,y,started,run
        if key in seen:
            continue
        seen.add(key)
        for k in ((0,1,2) if started else (0,2)):
            a,b=table[x][k],table[y][k]
            if k==1:
                if a[0] or (not skip_all and not run and b[0]):
                    return prefix+'?.'
                pending.append((a[1],y if run or skip_all else b[1],True,True,prefix+'.'))
                continue
            sign='-+'[k//2]
            if a[0]!=b[0]:
                return prefix+'?'+sign
            for gain in range(1+a[0]):
                item='ab'[k//2]
                letter=(item.upper() if gain else item) if a[0] else sign
                pending.append((a[1+gain],b[1+gain],True,False,prefix+letter))
    return ''


@cache
def status(code):
    table=machine(code)
    repeat=coalescing(table)
    omitted=coalescing(table,True)
    return dict(repeat_error=repeat,omit_error=omitted,once=int(not repeat and bool(omitted)))


def history(line):
    good=[status(node.code)['once'] for node in line]
    check(good[-1],'exact controller must handle arbitrary runs')
    first=good.index(1)
    recent=max((j+1 for j,v in enumerate(good) if not v),default=0)
    node=line[recent]
    item=dict(first_once=line[first].born,continuous_once=node.born,once_id=node.id)
    if recent:
        p=line[recent-1]
        effect=contrast(p.code,node.code)
        item.update(once_bit=effect['bit'],once_single=effect['single'],
                    once_any=effect['any_length'],previous_repeat=status(p.code)['repeat_error'])
    return item


def assess(routes,nodes,assessor):
    ids=sorted({r['once_id'] for r in routes if 0<r['continuous_once']<nodes[r['id']].born})
    results=[]
    for i in ids:
        x=nodes[i]
        proxy=SimpleNamespace(id=i,child=x.code,original=nodes[x.parent].code)
        results.extend(assessor(proxy))
    return results
