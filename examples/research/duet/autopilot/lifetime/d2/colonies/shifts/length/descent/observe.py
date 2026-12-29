"""Finite behavior comparisons and replay of the actual first-generation carriers."""
from collections import Counter, defaultdict, deque, namedtuple
from dataclasses import dataclass
from functools import cache

from .. import analysis as length
from ...theory import rules
from ...theory.rules import check

LAST=262144
LENGTHS=(1,2,4,5)
Entry = namedtuple('Entry','id parent born end status births sign mode label child original '
                   'previous prior_word members branch_end final exits')
Event = namedtuple('Event','id tick cue sign rule state eat delta dest energy left')
Node = namedtuple('Node','id parent born end births label root code')


def read_entries(path):
    entries=[]
    for line in path.read_text().splitlines():
        terms=line.split()
        entries.append(Entry(*(v if k in (4,9,10,12) else int(v) for k,v in enumerate(terms))))
    return entries


def read_nodes(path):
    nodes={}
    for line in path.read_text().splitlines():
        *numbers,code=line.split()
        item=Node(*map(int,numbers),code)
        check(item.id not in nodes and (not item.parent or item.parent in nodes),'node order')
        nodes[item.id]=item
    return nodes


def read_events(path):
    groups=defaultdict(list)
    for line in path.read_text().splitlines():
        e=Event(*map(int,line.split()))
        groups[e.id].append(e)
    return groups


@cache
def machine(code):
    return length.d.machine(code,1)


def witness(a,b,limit):
    """Shortest action mismatch. Limit 0 excludes gaps, 1 excludes repeated blanks.

    Limit None accepts all positive lengths. Signed gathers may independently
    succeed or fail. Outside an observed life there is no death truncation.
    """
    pending=deque([(0,0,False,'')])
    seen=set()
    while pending:
        x,y,allowed,prefix=pending.popleft()
        key=(x,y,allowed)
        if key in seen:
            continue
        seen.add(key)
        for k in ((0,1,2) if allowed else (0,2)):
            u=a[x][k]
            v=b[y][k]
            token='-.+'[k]
            if u[0]!=v[0]:
                return prefix+'?'+token
            for gain in range(1+int(u[0] and k!=1)):
                if u[0] and k!=1:
                    letter='ab'[k//2]
                    token=letter.upper() if gain else letter
                after=limit is None or (limit==1 and k!=1)
                pending.append((u[1+gain],v[1+gain],after,prefix+token))
    return ''


@cache
def reference(code,limit):
    if limit is None and not length.exact(code):
        return -1
    for label,model in enumerate(length.REFS):
        if not witness(machine(code),model,limit):
            return label
    return -1


@cache
def change(a,b):
    changes=[j for j in range(56) if a[j]!=b[j]]
    check(len(changes)==1,'one changed field')
    idx=changes[0]
    old,new=int(a[idx]),int(b[idx])
    check((old^new).bit_count()==1,'one changed bit')
    bit=(old^new).bit_length()-1
    if idx<8:
        state,cue,kind=idx,bit-1,'action'
        before,after=(old>>bit)&1,(new>>bit)&1
    else:
        state,cue=(idx-8)//6,(idx-8)%6//2-1
        kind='gain' if idx%2 else 'no_rise'
        before,after=old,new
    return dict(bit=idx*3+bit,state=state,cue=cue,kind=kind,before=before,after=after)


@cache
def contrast(a,b):
    x,y=machine(a),machine(b)
    return dict(change(a,b),signed=witness(x,y,0),single=witness(x,y,1),
                any_length=witness(x,y,None))


def payment(eat,cue,sign):
    return -1 if not eat else (6 if cue==sign else -10)


def observe(entry,events,keep=False,descendant=False):
    """Match the unchanged parent table from birth only until first action divergence."""
    child=machine(entry.child)
    parent=machine(entry.original)
    check(reference(entry.child,None)==entry.label,'child label')
    if not descendant:
        check(not length.exact(entry.original),'parent already exact')
    edit=contrast(entry.original,entry.child)
    check(descendant or edit['any_length'],'entry without an observable change')
    check(len(events)==min(entry.end,LAST)-entry.born,'missing turns')
    sign,mode,label=entry.sign,entry.mode,entry.label
    state=shadow=0
    energy=64
    pending=run=previous=0
    counts=Counter()
    activation=None
    difference=dict(first=None,at_return=None,length=None,repeated_seen=None,advantage=None)
    records=[]
    for j,e in enumerate(events,1):
        check((e.id,e.tick,e.state,e.energy)==(entry.id,entry.born+j,state,energy)
              and energy>0,'pre-action reconstruction')
        first_return=False
        if not e.cue:
            check(pending>0 and e.left==pending-1,'gap countdown')
            run+=1
            counts['blanks']+=1
            if run==2:
                counts['repeats']+=1
            if e.left==0:
                counts['changes']+=mode!=e.rule
                mode=e.rule
                if mode:
                    sign=-sign
        else:
            check(not pending and e.left in (0,*LENGTHS),'gap onset')
            if run:
                previous=run
                first_return=True
                counts[f'n{previous}']+=1
                run=0
        pending=e.left
        check((sign,mode)==(e.sign,e.rule),'hidden schedule')
        action=child[state][e.cue+1]
        rising=e.delta>0
        check(action[0]==e.eat and (label<0 or e.eat==rules.action(label,e.cue)) and
              payment(e.eat,e.cue,sign)==e.delta and action[1+rising]==e.dest,
              'actual decision')
        correct=e.eat==(e.cue==sign)
        counts['returns']+=first_return
        counts['correct_returns']+=first_return and correct
        counts['harvests']+=e.eat
        counts['harmful']+=e.delta==-10
        field=state if edit['kind']=='action' else 8+6*state+2*(e.cue+1)+int(rising)
        used=(field==edit['bit']//3 and
              (e.cue==edit['cue'] if edit['kind']=='action' else energy+e.delta>0))
        if used:
            counts['edge_uses']+=1
            if activation is None:
                activation=e.tick
        alternative=delta=None
        if shadow is not None:
            row=parent[shadow][e.cue+1]
            alternative=row[0]
            if alternative!=e.eat:
                check(activation is not None,'divergence before edit')
                delta=e.delta-payment(alternative,e.cue,sign)
                difference=dict(first=e.tick,at_return=int(first_return),
                                length=run if not e.cue else previous,
                                repeated_seen=int(counts['repeats']>0),advantage=delta)
                check((counts['blanks']>0 or edit['signed']) and
                      (counts['repeats']>0 or edit['single']),'history contradiction')
                shadow=None
            else:
                shadow=row[1+rising]
        if keep:
            records.append(dict(**e._asdict(),ideal=label,return_length=previous if first_return else 0,
                                used=int(used),parent_eat=alternative,advantage=delta))
        if label>=0:
            label=rules.advance('runs',label,e.cue,rising)
        state=e.dest
        energy+=e.delta
        if energy>=128:
            counts['births']+=1
            energy-=64
    check(counts['births']==entry.births and (energy<=0)==(entry.status=='D'),
          'fate or offspring')
    fields=['harvests','harmful','blanks','changes','returns','correct_returns',
            'n1','n2','n4','n5','repeats','edge_uses']
    result=dict(turns=len(events),first_use=activation,**{k:counts[k] for k in fields},
                **difference)
    return result,records
