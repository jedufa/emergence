"""Causal controls. Their inputs are the current cue and the observed rise only."""
from fractions import Fraction
from itertools import product

SIGNS = (-1, 1)
CUES = (-1, 0, 1)
SCHEMES = ('hold', 'reverse', 'switch', 'runs', 'odd')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def preferred(state):
    return 2 * (state & 1) - 1


def action(state, cue):
    """1 for gather, 0 for rest."""
    return int(cue == preferred(state))


def advance(rule, state, cue, rise):
    """Low bit indicates preferred food. Bit 1 indicates reversal belief.

    'runs' uses bit 2 to flag an already counted interruption, only in
    reversing mode. 'odd' uses bit 2 for gap parity since the last meal
    and assumes one blank per gap. All variants rest on blanks.
    """
    check(rule in SCHEMES and cue in CUES, 'unknown rule or cue')
    took = action(state, cue)
    check(not rise or took, 'cannot observe a rise at rest')
    prefer = state & 1
    reverse = (state >> 1) & 1
    if cue == 0:
        if rule == 'runs':
            if not reverse or state >= 4:
                return state
            return 4 + (prefer ^ 1)
        if rule == 'odd':
            return state ^ 4 ^ reverse
        return state ^ reverse
    if rule == 'runs' and state >= 4:
        reverse = 1
    if rule == 'odd' and not took:
        return state
    if took and not rise:
        prefer ^= 1
        if rule in ('switch', 'runs') or (rule == 'odd' and state >= 4):
            reverse ^= 1
    return prefer + 2 * reverse


def start(rule):
    return 2 if rule == 'reverse' else 0


def four_state_code():
    """Compact 60-bit encoding for an offline comparison with the single-blank rule."""
    genome = 0
    for s, cue in product(range(4), CUES):
        j = 3*s + 1 + cue
        take = action(s, cue)
        genome |= take << j
        for rise in (0, 1):
            # A rise while resting is unreachable. Use the actual rest transition.
            target = advance('switch', s, cue, take and rise)
            genome |= target << (12 + 4*j + 2*rise)
    return genome


def meal_mode(estimate, modes, noise=0):
    """Prediction for a checker with the hidden record, never an input to a cell."""
    value = estimate
    for mode in modes:
        value ^= estimate ^ mode
    return value ^ noise


class Belief:
    """Exact ideal observer. Does not pass hidden states to any acting control.

    Before a new gap, flip the mode independently with probability q.
    Before each signed offer after the first, the sign independently
    changes with probability p. A gap is counted at its first blank.
    A sign in the middle of a gap always denotes the upcoming sign,
    before any further unrelated change.
    """
    def __init__(self, p=0, q=0):
        self.p, self.q = Fraction(p), Fraction(q)
        check(0 <= self.p <= 1 and 0 <= self.q <= 1, 'probability')
        self.mass = {s: Fraction(1, 4) for s in product(SIGNS, (0, 1))}
        self.started = self.blank = False

    def before(self, cue):
        """Apply the prior transition. A rest or an omitted observation adds no evidence."""
        check(cue in CUES and (cue or self.started), 'invalid cue history')
        if not cue and self.blank:
            return
        if not cue or self.started:
            change = self.p if cue else self.q
            weights = {}
            for (sign, mode), probability in self.mass.items():
                for flip, w in enumerate((1-change, change)):
                    if not w:
                        continue
                    new_mode = mode if cue else mode ^ flip
                    turn = flip if cue else new_mode
                    key = (sign if not turn else -sign, new_mode)
                    weights[key] = weights.get(key, 0) + w * probability
            self.mass = weights
        self.started, self.blank = True, cue == 0

    def paying(self, cue):
        check(cue in SIGNS, 'signed choice expected')
        return sum((p for (s, _), p in self.mass.items() if s == cue), Fraction())

    def reversing(self):
        return sum((p for (_, m), p in self.mass.items() if m), Fraction())

    def observe(self, cue, took, rise):
        """Condition only on a meal the subject actually sampled."""
        check(cue in CUES and (not rise or took), 'invalid feedback')
        if not took:
            return
        check(cue in SIGNS, 'a blank is not a meal')
        keep = {key: p for key, p in self.mass.items() if (key[0] == cue) == bool(rise)}
        total = sum(keep.values())
        check(total > 0, 'feedback impossible under the declared model')
        self.mass = {key: p/total for key, p in keep.items()}
