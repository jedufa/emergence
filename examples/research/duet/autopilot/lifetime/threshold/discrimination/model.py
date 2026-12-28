"""Exact scalar decisions on the calibrated tape and a separate timing check."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product

from ..feasibility import native, scan

t, e, check = native.t, native.e, native.check
LENGTHS = (6, 8, 10, 12)
SCENTS = (39, 41, 0, 62, -15)
SIDES = ('N', 'A', 'B', 'H')
BINARY = (0, 5)
REST, GATHER = BINARY


def donor():
    item, cap = next((it, cap) for it, cap in t.o.entries()
                     if it['seed'] == 1782119077 and it['person']['uid'] == 169945)
    p = item['person']
    check((p['energy'], p['hidden']) == (16, [0, -18]), 'donor identity')
    strands, width, *_ = t.f.census.p.decode(cap)
    check(width == 2, 'donor width')
    data = [16, *p['policy']]
    for side in strands:
        data.extend([t.f.census.p.OFFSETS.index(len(side)), *side])
    data.extend(p['hidden'])
    return data, p['policy'], t.o.s.resolution(cap, p['policy'])[3]


def orders(n):
    for order in product((0, 1), repeat=n):
        if 2*sum(order) == n:
            yield ''.join(map(str, order))


def training_cue(side, n, tick, good):
    if side in ('N', 'H'):
        return 40
    good_cue = 41 if (side == 'A') == (tick < n//2) else 39
    return good_cue if good else 80-good_cue


def forced(action):
    policy = [0]*112
    policy[16*action] = 1
    return policy


def physical(rows):
    """The same UID and width as the assay, with ample energy and zero private votes."""
    check(len(rows) == max(LENGTHS)+2, 'short calibration')
    energy, health, tape = 128, 96, []
    for tick, row in enumerate(rows):
        d = t.step(row, {'policy': forced(GATHER)}, [0]*22, tick, 0, 0,
                   energy, health, [0, 0], 0, 1)
        check(d['action'] == GATHER and d['alive'] and d['fee'] == 0 and
              d['stock'] <= 159 and -127 < d['features'][15] < 127, 'invalid calibration')
        energy, health = d['after'], d['remaining']
        tape.append(d)
    return tape


class Transcript:
    """Compare every native field and hash full rows in deterministic order."""

    def __init__(self, stream):
        self.stream = stream
        self.sha = sha256()
        self.decisions = 0
        self.ties = 0

    def emit(self, tag, *row):
        data = (tag + ' ' + ' '.join(map(str, row)) + '\n').encode('ascii')
        if self.stream is not None:
            got = next(self.stream, None)
            check(data == got, f'row mismatch at {self.decisions}, expected {data!r}, got {got!r}')
        self.sha.update(data)
        self.decisions += int(tag == 'step')


@dataclass(frozen=True)
class Decision:
    action: int
    after: int
    hidden: tuple
    alive: bool
    scores: tuple
    features: tuple


@dataclass
class Path:
    status: str
    energy: int
    hidden: tuple
    balances: tuple
    queries: dict
    extra: 'Path | None' = None


def step(tape, policy, genes, log, tick, state, stock, cue, good, mode='intact'):
    """Full scalar recurrence and all seven motor scores, checked against raw native bytes."""
    energy, hidden = state
    frame = tape[tick]
    check(energy > 0 and 7 <= stock <= frame['stock'], 'invalid live offer')
    f = scan.features(tape, tick, energy, stock, cue)
    silent = mode in ('silent', 'rest', 'gather')
    votes = [0]*7 if silent else scan.private(hidden, genes)
    if mode in ('rest', 'gather'):
        policy = forced(GATHER if mode == 'gather' else REST)
    scores = t.o.s.source.dot(policy, f, votes)
    if not silent:
        check(tuple(votes) == tuple(96*e.sign(hidden[1])*w for w in (0, -2, 0, 0, 1, -1, 0)),
              'analytic private votes disagree')
    action = scores.index(max(scores))
    log.ties += int(scores.count(scores[action]) > 1)
    check(action in BINARY, 'nonstationary action needs independent physical ledger')
    intake = int(action == GATHER)*(14*good-7)
    after = energy + intake - int(action != REST) - frame['fee']
    alive = after > 0 and frame['remaining'] > 0
    updated = tuple(e.next_hidden(genes, hidden, after)) if alive else hidden
    if alive:
        check(updated == (0, max(-1023, min(1023, -after-hidden[1]))), 'private recursion')
    log.emit('step', tick, 1, tick, 0, 0, cue, good, stock, action, energy, frame['fee'],
             0, intake, after, frame['health'], frame['remaining'], int(alive), frame['terrain'],
             *hidden, *updated, *f, *scores)
    return Decision(action, after, updated, alive, tuple(scores), tuple(f))


def phase(order):
    """Parity majority. Equal counts are split between good and bad in scoring."""
    advantage = order[1::2].count('1') - order[::2].count('1')
    return e.sign(advantage)


def analytic_h(order):
    return -18 + 8*(len(order)//2) - 14*order[1::2].count('1')


def analytic_scores(order, silent, extra=False):
    h = analytic_h(order)
    sign = e.sign(-(22-len(order))-h if extra else h)
    return tuple(s+96*sign*w for s, w in zip(silent, (0, -2, 0, 0, 1, -1, 0), strict=True))


def train(tape, policy, genes, log, order, side):
    n = len(order)
    log.emit('path', n, int(order, 2), SIDES.index(side))
    state, balances = (16, (0, -18)), []
    for tick, good in enumerate(map(int, order)):
        cue = training_cue(side, n, tick, good)
        cap = tape[tick]['stock']
        stock = cap if side == 'H' and tick >= 10 else min(75, cap)
        d = step(tape, policy, genes, log, tick, state, stock, cue, good)
        state = d.after, d.hidden
        balances.append(d.after)
        if not d.alive or d.action != GATHER:
            status = ('D' if not d.alive else 'R') + str(tick+1)
            return Path(status, *state, tuple(balances), {})
        check(abs(d.hidden[1]) < 1023, 'clipped training state')
        if tick % 2:
            h = -18+sum(balances[::2])-sum(balances[1::2])
            check(d.hidden == (0, h) and h == analytic_h(order[:tick+1]), 'alternating sum')
    check(state[0] == 16-n, 'balanced energy')
    return Path('C', *state, tuple(balances), {})
