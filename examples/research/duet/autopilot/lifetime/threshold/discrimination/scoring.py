"""Both timing laws and the scent comparison, including the negative controls."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations

from .model import GATHER, REST, analytic_scores, check, phase, training_cue


def outcomes(sign):
    """Weights in half units keep ties exact through the entire computation."""
    return ((0, 1), (1, 1)) if not sign else ((int(sign > 0), 2),)


def payoff(q, good, action):
    return q['gather' if action == GATHER else 'rest', good]


class Scores:
    columns = ('n', 'group', 'probe', 'law', 'rule', 'bad2', 'good2',
               'correct2', 'delta2', 'change2', 'alive2', 'equal_accuracy',
               'equal_delta', 'equal_change', 'equal_survival')

    def __init__(self):
        # Order count, correct, change since query, change since start and survived.
        self.cells = defaultdict(lambda: [[0]*5, [0]*5])

    def add(self, group, q, energy, good, weight, actions):
        for name, action in actions.items():
            d = payoff(q, good, action)
            check(d.action == action, 'payoff action mismatch')
            values = [1, int(action == GATHER*good), d.after-energy, d.after-16, int(d.alive)]
            cell = self.cells[group+(name,)][good]
            for i, v in enumerate(values):
                cell[i] += weight*v

    def rows(self):
        for key, (bad, good) in sorted(self.cells.items()):
            totals = [b+g for b, g in zip(bad[1:], good[1:], strict=True)]
            equal = ['']*4
            if bad[0] and good[0]:
                equal = [(Fraction(bad[i], bad[0])+Fraction(good[i], good[0]))/2
                         for i in range(1, 5)]
            yield (*key, bad[0], good[0], *totals, *equal)


def rules(order, neutral, extra):
    scores = analytic_scores(order, neutral['silent', 0].scores, extra)
    sequence = order + ('1' if extra else '')
    return dict(rest=REST, gather=GATHER, last=GATHER*int(sequence[-1]),
                penultimate=GATHER*int(sequence[-2]), analytic=scores.index(max(scores)),
                silent=neutral['silent', 0].action)


def timing(scores, group, key, order, path):
    q = path.queries[key, 0]
    actions = rules(order, q, len(path.balances) == len(order)+1)
    sign = phase(order)
    actions.update(intact=q['intact', 0].action, even=GATHER*int(sign > 0), odd=GATHER*int(sign < 0))
    for law, direction in (('even', sign), ('odd', -sign)):
        for good, weight in outcomes(direction):
            scores.add((len(order), group, key, law), q, path.energy, good, weight, actions)


def last_at_cue(order, side, cue):
    n = len(order)
    for i in reversed(range(n)):
        good = int(order[i])
        if cue == training_cue(side, n, i, good):
            return GATHER*good
    return None


def binding(scores, groups, key, order, paths):
    n = len(order)
    both = len(set(order[n//2:])) == 2
    for cue in (39, 41):
        neutral = paths['N'].queries[key, cue]
        for group in ('all', 'both') if both else ('all',):
            counts = groups[group]
            choices = {}
            for side in ('A', 'B'):
                good = int((cue == 39) == (side == 'A'))
                path = paths[side]
                q = path.queries[key, cue]
                actions = rules(order, neutral, False)
                recent = last_at_cue(order, side, cue)
                if both:
                    check(recent == GATHER*good, 'recent quality should identify the final mapping')
                counts['unseen'] += int(recent is None)
                actions.update(intact=q['intact', 0].action, neutral=neutral['intact', 0].action,
                               at_cue=REST if recent is None else recent)
                choices[good] = actions['intact']
                scores.add((n, 'binding', key, group), q, path.energy, good, 2, actions)
            if choices[0] == choices[1]:
                counts['fixed'] += 1
            elif (choices[0], choices[1]) == (REST, GATHER):
                counts['correct'] += 1
            else:
                counts['opposite'] += 1


def direction(a, b):
    return {(0, 0): 'rest', (5, 5): 'gather', (0, 5): 'to_gather', (5, 0): 'to_rest'}[a, b]


def witness(order, path, key):
    q = path.queries[key, 0]
    return dict(order=order, balances=path.balances, hidden=path.hidden,
                intact=q['intact', 0].scores, silent=q['silent', 0].scores)


def contrasts(complete, key, extra=False):
    """Orient unordered pairs toward more good meals in even positions."""
    counts = defaultdict(Counter)
    first = {}
    groups = defaultdict(list)
    for order in complete:
        groups[(order+('1' if extra else ''))[-2:]].append(order)
    for suffix in sorted(groups):
        orders = sorted(groups[suffix], key=lambda s: (s[1::2].count('1'), s))
        for a, b in combinations(orders, 2):
            left, right = complete[a], complete[b]
            x = left.queries[key, 0]['intact', 0]
            y = right.queries[key, 0]['intact', 0]
            check(left.energy == right.energy and x.features == y.features, 'different present inputs')
            label = direction(x.action, y.action)
            strict = phase(a) == -1 and phase(b) == 1
            counts['suffix'][label] += 1
            if strict:
                counts['suffix_strict'][label] += 1
            elif not phase(a) or not phase(b):
                counts['suffix_with_tie'][label] += 1
            changed = [i for i in range(len(a)) if a[i] != b[i]]
            if len(changed) != 2 or changed[1] != changed[0]+1 or changed[1] >= len(a)-2:
                continue
            check(b[1::2].count('1') == a[1::2].count('1')+1, 'swap orientation')
            counts['adjacent'][label] += 1
            if strict:
                counts['adjacent_strict'][label] += 1
            if x.action != y.action and label not in first:
                first[label] = dict(before=witness(a, left, key), after=witness(b, right, key),
                                    features=x.features)
    return dict(counts=dict(counts), first=first, suffixes={k: len(v) for k, v in groups.items()})
