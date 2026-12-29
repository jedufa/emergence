"""Finite witness machines and lower-bound certificates for the specified histories."""
from itertools import product
from . import probe as p


def witness(size,initial=1):
    """Two signed preferences times three or four modes. Start expecting a reversal."""
    p.check(size in (6,8) and initial in p.SIGNS,'control')
    rows = []
    for s in range(size):
        row = []
        preferred = -initial if s&1 else initial
        stable, pending = bool(s&2), bool(s&4)
        for cue in (-1,0,1):
            take = int(cue==preferred)
            if not cue:
                if pending or (size==6 and stable):
                    target = s
                else:
                    target = (s|4)^int(not stable)
                row.append((0,target,target))
            elif take:
                # A non-paying harvest contradicts a pending prediction.
                hit = s&3
                miss = hit^1^(2 if pending else 0)
                row.append((1,miss,hit))
            else:
                row.append((0,s,s))
        rows.append(tuple(row))
    return tuple(rows)


def block(machine,state,paying,first=-1):
    """Only cue, chosen action and the resulting energy-rise bit enter the machine."""
    success = False
    for _ in range(6):
        take, loss, gain = machine[state][first+1]
        rose = take and first==paying
        success |= bool(rose)
        state = gain if rose else loss
        first = -first
    p.check(success and p.preference(machine[state])==paying,'block exposure or preference')
    return state


def pauses(machine,state):
    """Every endpoint after one or more blanks, even beyond an affordable lifetime."""
    visited = set()
    while True:
        eat,state,_ = machine[state][1]
        p.check(not eat,'blank action')
        if state in visited:
            return
        visited.add(state)
        yield state


def signature(machine,state):
    """Current preference, after a blank, and after each signed block then a blank."""
    def after(s):
        return p.preference(machine[next(pauses(machine,s))])
    return [p.preference(machine[state]),after(state),
            *(after(block(machine,state,y)) for y in p.SIGNS)]


def certificate(size,initial):
    """Reachable states. No query outcome is used by subsequent decisions."""
    machine = witness(size,initial)
    states = {}
    pending = {}
    for x in p.SIGNS:
        pre = block(machine,0,x)
        wait = next(pauses(machine,pre))
        pending[wait] = x
        for c in p.SIGNS:
            s = block(machine,wait,c)
            states[s] = (c,x*c)
    p.check(len(states)==4 and len(pending)==2,'insufficiently distinct histories')
    for s,(c,m) in states.items():
        p.check(signature(machine,s)==[c,c*m,-m,m],'pre-gap signature')
        if size==8:
            pending[next(pauses(machine,s))] = c
    for w,x in pending.items():
        p.check(signature(machine,w)[2:]==[x,x],'post-gap signature')
    p.check(len(states.keys() | pending.keys())==size,'incomplete state separation')
    return {str(k):signature(machine,k) for k in range(size)}


def verify(size,initial):
    """Closure for the stated block language, including transfer and repeat gaps."""
    machine = witness(size,initial)
    # Verify both initial signs, initial orders, first outcomes and all gap lengths.
    todo = set()
    for x,a,c,b in product(p.SIGNS,repeat=4):
        pre = block(machine,0,x,a)
        for q in pauses(machine,pre):
            todo.add((block(machine,q,c,b),c,x*c))
    seen = set()
    while todo:
        s,c,m = todo.pop()
        if (s,c,m) in seen:
            continue
        seen.add((s,c,m))
        p.check(p.preference(machine[s])==c,'current sign')
        for y,b in product(p.SIGNS,repeat=2):
            # No intervening blank. A new paying sign is unrelated to the gap rule.
            todo.add((block(machine,s,y,b),y,m))
        for q in pauses(machine,s):
            p.check(p.preference(machine[q])==c*m,'gap interpretation')
            # After an informative gap the eight-state machine can revise either mode.
            for y in (p.SIGNS if size==8 else (c*m,)):
                for b in p.SIGNS:
                    todo.add((block(machine,q,y,b),y,c*y))
    p.check(len(seen)==4,'unreachable association')
    return certificate(size,initial)


def stable_then_flip(machine):
    """Stable first gap, then an unexpected switch, then a probe after the next gap."""
    s = block(machine,0,1)
    for y in (1,-1):
        s = block(machine,next(pauses(machine,s)),y)
    return p.preference(machine[next(pauses(machine,s))])
