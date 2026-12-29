"""Finite reachability and pairwise lower-bound certificates for clean gap rules."""
from collections import deque
from itertools import combinations, product
from .rules import SIGNS, CUES, action, advance, check, preferred, meal_mode

BIRTH, FOOD, BLANK = 0, 1, 2
INITIAL = frozenset(product(SIGNS, (0, 1)))


def signed(cue):
    return 'a' if cue < 0 else 'b'


def successors(belief, state, place, rule):
    """Enumerate all observations a decision could actually produce.

    Last field is a human-readable observation. Capitals are gains,
    lower case gathers with losses, dots are blanks, +/- are rests
    on a positive or negative cue. Either outcome of an untouched
    offer gives the same symbol.
    """
    for cue in SIGNS:
        take = action(state, cue)
        for rise in (False, True):
            keep = frozenset((s, m) for s, m in belief if (take and cue == s) == rise)
            if not keep:
                continue
            token = signed(cue) if take else ('+' if cue > 0 else '-')
            yield keep, advance(rule, state, cue, rise), FOOD, int(take and not rise), (
                token.upper() if rise else token)
    if place == FOOD or (place == BLANK and rule == 'runs'):
        after = frozenset((-s if m and place == FOOD else s, m) for s, m in belief)
        yield after, advance(rule, state, 0, False), BLANK, 0, '.'


def label(sign, mode, blank):
    prefix = 'B' if mode and blank else 'R' if mode else 'S'
    return prefix + ('+' if sign == 1 else '-')


def legal(place, cue, arbitrary):
    return cue != 0 or place == FOOD or (arbitrary and place == BLANK)


def distinguish(left, right, arbitrary):
    """Find a common future forcing different actions before any different feedback.

    Inputs are settled physical contexts (paying sign, mode, last symbol).
    This search does not consult the achieving controller or its transitions.
    """
    todo = deque([(left, right, '')])
    seen = set()
    while todo:
        a, b, suffix = todo.popleft()
        if (a, b) in seen:
            continue
        seen.add((a, b))
        for cue in CUES:
            if not all(legal(x[2], cue, arbitrary) for x in (a, b)):
                continue
            if cue:
                word = suffix + signed(cue)
                if (cue == a[0]) != (cue == b[0]):
                    return word
                # Both must gather with a gain, or both must rest.
                todo.append(((a[0], a[1], FOOD), (b[0], b[1], FOOD), word))
            else:
                def interrupted(x):
                    sign, mode, place = x
                    return (-sign if mode and place == FOOD else sign, mode, BLANK)
                todo.append((interrupted(a), interrupted(b), suffix+'.'))
    raise ValueError('indistinguishable contexts')


def verify(rule):
    """Reach a fixed point, independent of any finite lifetime horizon."""
    check(rule in ('switch', 'runs'), 'clean rule')
    arbitrary = rule == 'runs'
    start = (INITIAL, 0, BIRTH, 0)
    todo, paths = deque([start]), {start: ''}
    states, contexts, witnesses = set(), {}, {}
    edges = maximum = 0
    while todo:
        node = todo.popleft()
        possible, state, place, losses = node
        signs = {s for s, _ in possible}
        states.add(state)
        maximum = max(maximum, losses)
        check(losses <= 2 and not action(state, 0), 'cost or blank violation')
        if len(signs) == 1:
            check(preferred(state) in signs, 'wrong when the paying sign is identified')
        if len(possible) == 1:
            (s, m), = possible
            # For the four-state lower bound choose signed endpoints only.
            if place == FOOD or (arbitrary and m):
                name = label(s, m, place == BLANK)
                contexts[name] = (s, m, place)
                witnesses.setdefault(name, paths[node])
        for after, target, phase, harmful, token in successors(possible, state, place, rule):
            edges += 1
            if phase == FOOD and token in 'aAbB':
                check({s for s, _ in after} == {preferred(target)}, 'meal attribution')
            if len(possible) == 1:
                check(len(after) == 1 and not harmful, 'loss of identified rule')
            child = after, target, phase, losses+harmful
            if child not in paths:
                todo.append(child)
                paths[child] = paths[node]+token
    count = 6 if arbitrary else 4
    check(len(states) == len(contexts) == count and maximum == 2, 'unexpected class count')
    pairs = {a+' '+b: distinguish(contexts[a], contexts[b], arbitrary)
             for a, b in combinations(sorted(contexts), 2)}
    return dict(control_states=len(states), observer_nodes=len(paths), edges=edges,
                most_harmful_meals=maximum, histories=witnesses, separating_cues=pairs)


def verify_meal_law(rule):
    """Induction on inter-meal events including arbitrary unseen disturbances.

    Nodes track the controller state including the estimated sign, true sign, parity
    of outside flips, XOR of intervening gap modes, parity of gap count,
    initial mode estimate, and whether the last step was a blank.
    The finite induction starts after an earned meal fixes the current sign.
    """
    check(rule in ('switch','runs'), 'clean rule')
    nodes = {(s, preferred(s), 0, 0, 0, s//2, False) for s in range(4)}
    todo = list(nodes)
    while todo:
        state, sign, z, parity, odd, initial, blank = todo.pop()
        cue = preferred(state)
        after = advance(rule, state, cue, cue == sign)
        check(preferred(after) == sign and after//2 == initial ^ (initial & odd) ^ parity ^ z,
              'meal law disagreement')
        children = [
            (state, -sign, 1-z, parity, odd, initial, blank),
            (advance(rule, state, -cue, False), sign, z, parity, odd, initial, False)]
        if not blank:
            for mode in (0, 1):
                children.append((advance(rule, state, 0, False), -sign if mode else sign,
                                 z, parity ^ mode, 1-odd, initial, True))
        elif rule == 'runs':
            children.append((advance(rule, state, 0, False), sign, z, parity, odd, initial, True))
        for child in children:
            if child not in nodes:
                nodes.add(child)
                todo.append(child)
    return len(nodes)


def replay(rule, actual, events):
    """Signed inputs optionally preceded by an unrelated flip. Blank inputs carry a mode.

    The hidden columns generate outcomes. Only cues and observed rises
    enter the control, including when a meal would have paid at rest.
    """
    state, blank = 0, False
    tokens, correct = '', []
    for cue, change in events:
        if cue or not blank:
            actual = -actual if change else actual
        eat = action(state, cue)
        rise = eat and cue == actual
        if cue:
            token = signed(cue) if eat else ('+' if cue > 0 else '-')
            tokens += token.upper() if rise else token
            correct.append(int(eat == (actual==cue)))
        else:
            tokens += '.'
        state = advance(rule, state, cue, rise)
        blank = not cue
    return dict(observed=tokens, hits=correct)


def examples():
    """Distinct worlds can produce the same observations and require opposite choices."""
    check(meal_mode(0, [0, 1]) == meal_mode(0, [1, 0]) == 1, 'ambiguous last mode')
    check(meal_mode(0, [0], 1) == meal_mode(0, [1], 0) == 1, 'change confounding')
    check(meal_mode(0, [], 1) == 1, 'spurious mode switch')
    a, b = (-1, 0), (1, 0)
    even = [replay('switch', -1, [a, (0,m), b, (0,m), a]) for m in (0, 1)]
    check(even[0]['observed']==even[1]['observed'] and even[0]['hits']!=even[1]['hits'],
          'hidden opposition')
    repeated = [a, (0,1), a, (0,1), (0,1), a]
    short = replay('switch', -1, repeated)
    long = replay('runs', -1, repeated)
    check(short['hits'][-1]==0 and long['hits'][-1]==1, 'even interruption')
    noisy = [a, (-1,1), (0,0), b]
    wrong = replay('switch', -1, noisy)
    guarded = replay('odd', -1, noisy)
    check(wrong['hits'][-1]==0 and guarded['hits'][-1]==1, 'unrelated flip')
    # The odd-only guard ignores an even-gap contradiction. This can lose
    # a real mode change when two different modes occur between meals.
    changed = [a,(0,0),b,(0,1),a,(0,1),a]
    fast = replay('switch', -1, changed)
    slow = replay('odd', -1, changed)
    check(fast['hits'][-1]==1 and slow['hits'][-1]==0, 'unneeded guard')
    return dict(even_gaps=even, repeated_blanks=dict(switch=short,runs=long),
                unrelated_flip=dict(switch=wrong,odd=guarded),
                rule_change=dict(switch=fast,odd=slow))
