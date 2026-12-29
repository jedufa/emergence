"""Structural test and independent finite observer for 60-bit threshold controllers."""
from collections import Counter, deque
from itertools import permutations, product

from .rules import SIGNS, action, advance, check

STATES = range(4)
REJECT = 0
CLEAN = 1
TOGGLE = 2


def destination(genome, state, cue, rise):
    return (genome >> (12 + 4*(3*state + 1 + cue) + 2*int(rise))) & 3


def rows_of(genome):
    check(type(genome) is int and 0 <= genome < 1<<60, '60-bit code expected')
    rows = tuple((genome >> (3*i)) & 7 for i in STATES)
    check(all(r not in (2, 5) for r in rows), 'non-threshold action row')
    return rows


def classify(genome):
    """0 fails, 1 exact when the rule is fixed, 2 also exact on arbitrary feedback.

    Assumes full four-state access, a one-blank gap and initial state zero.
    The second class is behaviorally equivalent to the proposed switch
    rule up to initial preference, initial mode guess and row relabeling.
    It need not use the same guessed mode or action at birth.
    """
    rows = rows_of(genome)
    if any(r not in (1, 4) for r in rows):
        return REJECT
    blanks = tuple(destination(genome, i, 0, False) for i in STATES)
    # Low bit gives the preferred sign. High bit predicts a reversal.
    labels = tuple((r==4) + 2*(r!=rows[blanks[i]]) for i,r in enumerate(rows))
    if len(set(labels))!=4:
        return REJECT
    full = True
    for i, label in enumerate(labels):
        cue = 1 if rows[i]==4 else -1
        if (labels[blanks[i]] != (label ^ (label>>1)) or
                destination(genome, i, cue, True) != i or
                destination(genome, i, -cue, False) != i):
            return REJECT
        if labels[destination(genome, i, cue, False)] != (label ^ 3):
            if labels[0]>=2 or rows[i]==rows[0]:
                return REJECT
            full = False
    return TOGGLE if full else CLEAN


def first_error(genome):
    """Breadth-first check independent of state labels or the harmful-edge test.

    State includes the support of the posterior over hidden sign and rule.
    Witness prefix uses A/B for successful gathers, a/b for losses, -/+
    for rests and a dot for a blank. The question is asked before the
    next signed choice. Nonselective tables fail this policy class by design.
    """
    rows = rows_of(genome)
    if any(r not in (1, 4) for r in rows):
        return 'nonselective row'
    root = (0, frozenset(product(SIGNS, (0, 1))), False)
    paths = {root: ''}
    queue = deque([root])
    while queue:
        node = queue.popleft()
        i, belief, gap_allowed = node
        prefix = paths[node]
        signs = {s for s,_ in belief}
        if len(signs)==1 and rows[i] != (1 if -1 in signs else 4):
            return prefix
        branches = []
        if gap_allowed:
            after = frozenset((-s if mode else s, mode) for s,mode in belief)
            branches.append((0, False, after, '.'))
        for cue in SIGNS:
            take = rows[i] >> (cue+1) & 1
            if not take:
                branches.append((cue, False, belief, '-' if cue<0 else '+'))
                continue
            for sign in signs:
                evidence = frozenset(pair for pair in belief if pair[0]==sign)
                letter = 'a' if cue<0 else 'b'
                branches.append((cue, cue==sign, evidence, letter.upper() if cue==sign else letter))
        for cue,rise,evidence,token in branches:
            nxt = (destination(genome, i, cue, rise), evidence, cue!=0)
            if nxt not in paths:
                queue.append(nxt)
                paths[nxt] = prefix+token
    return None


def universal(genome, initial):
    """Compare on all possible observed signed sequences, independent of food laws."""
    rows = rows_of(genome)
    pending = [(0,initial,False)]
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        state, target, gap_allowed = node
        for cue in ((-1,0,1) if gap_allowed else SIGNS):
            eat = (rows[state]>>(1+cue))&1
            if eat!=action(target,cue):
                return False
            for rise in range(eat+1):
                pending.append((destination(genome,state,cue,rise),
                                advance('switch',target,cue,rise),cue!=0))
    return True


def encode(labels, losses):
    """Enumerate all free harmful destinations after the forced settled edges."""
    g = 0
    for i,label in enumerate(labels):
        cue = 1 if label&1 else -1
        g |= 1 << (3*i+1+cue)
        blank = labels.index(label ^ (label>>1))
        for sign,rise,j in ((cue,0,losses[i]),(cue,1,i),(-cue,0,i),(0,0,blank)):
            g |= j << (12+4*(3*i+1+sign)+2*rise)
    return g


def count():
    """Enumerate 24 labellings × 256 completions. Factor out impossible rises."""
    counts = Counter()
    for labels in permutations(STATES):
        for loss in product(STATES, repeat=4):
            g = encode(labels, loss)
            result = classify(g)
            check((result>0)==(first_error(g) is None), 'clean observer mismatch')
            check((result==TOGGLE)==universal(g,labels[0]), 'toggle observer mismatch')
            counts[labels[0],result]+=1
    silent = 4**8
    groups = []
    for initial in STATES:
        clean = counts[initial,CLEAN]+counts[initial,TOGGLE]
        full = counts[initial,TOGGLE]
        check(clean==(96 if initial<2 else 6) and full==6, 'count drift')
        groups.append(dict(initial=initial, clean=clean, full=full))
    return dict(reduced_checked=sum(counts.values()), unreachable_gain_factor=silent,
                per_initial=groups, legal_genomes=6**4*4**24,
                clean_genomes=sum(row['clean'] for row in groups)*silent,
                full_genomes=sum(row['full'] for row in groups)*silent,
                standard_start_full_genomes=groups[0]['full']*silent)
