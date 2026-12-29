"""One blank per gap. Exact comparison with the odd-gap guard on all signed outcomes."""
from collections import deque
from itertools import combinations
from .rules import SIGNS, action, advance, check, preferred


def guard(state, cue, rise):
    """Second implementation. Bit 2 counts gaps modulo two since birth or last meal."""
    sign, mode, odd = state & 1, (state >> 1)&1, state >> 2
    if not cue:
        return (sign ^ mode) + 2*mode + 4*(1-odd)
    if cue != 2*sign-1:
        return state
    if not rise:
        return (1-sign)+2*(mode ^ odd)
    return sign+2*mode


def reference(start=0):
    """Return action rows and flattened transition targets in 60-bit-style index order.

    Each row is a three-bit integer. Destination index = 2*(3*i+1+cue)+rise.
    This logical format is independent of the experiment's storage order.
    """
    check(0<=start<8, 'start')
    # Place the requested label at physical state zero. Swap its old index with zero.
    order = list(range(8))
    order[0], order[start] = order[start], order[0]
    rows = [1 if i%2==0 else 4 for i in order]
    dest = [order.index(guard(i,cue,rise)) for i in order
            for cue in (-1,0,1) for rise in (False,True)]
    return rows,dest


def matches(rows, destinations, start=0):
    """The test graph compares actions, allowing state relabeling and silent alleles."""
    check(0<=start<8 and len(rows)==8 and len(destinations)==48, 'shape')
    check(all(r in (0,1,3,7,6,4) for r in rows) and
          all(type(d) is int and d in range(8) for d in destinations), 'invalid table')
    nodes = [(start,0,False)]
    seen = set()
    while nodes:
        key = nodes.pop()
        if key in seen:
            continue
        seen.add(key)
        expected, actual, allow_gap = key
        for cue in ((-1,0,1) if allow_gap else SIGNS):
            eat = (rows[actual]>>(1+cue))&1
            if eat!=action(expected,cue):
                return False
            for rise in range(eat+1):
                child = destinations[2*(3*actual+1+cue)+rise]
                nodes.append((advance('odd',expected,cue,rise),child,cue!=0))
    return True


def certificate():
    histories = {}
    seen = {(0,False)}
    todo = deque([(0,False,'')])
    while todo:
        i, allow_gap, path = todo.popleft()
        if allow_gap:
            histories.setdefault(str(i),path)
        for cue in ((-1,0,1) if allow_gap else SIGNS):
            take = action(i,cue)
            for rise in range(take+1):
                target = guard(i,cue,rise)
                check(target==advance('odd',i,cue,rise), 'reference disagreement')
                token = '.' if not cue else ('-' if cue<0 else '+')
                if take:
                    token = 'a' if cue<0 else 'b'
                key = target,cue!=0
                if key not in seen:
                    todo.append((*key,path+(token.upper() if rise else token)))
                    seen.add(key)
    check(len(histories)==8, 'unreachable guard state')
    suffixes = {}
    for u,v in combinations(range(8),2):
        i,j = u,v
        word = ''
        if (u ^ v) == 4:
            # A harmful gather on a cue taken by both separates their mode guesses.
            cue = preferred(i)
            word = 'a' if cue<0 else 'b'
            i,j = guard(i,cue,False),guard(j,cue,False)
        if preferred(i)==preferred(j):
            word += '.'
            i,j = guard(i,0,False),guard(j,0,False)
        check(action(i,-1)!=action(j,-1), 'inseparable labels')
        suffixes[f'{u} {v}'] = word+'?'
    return dict(after_signed=histories,suffixes=suffixes)
