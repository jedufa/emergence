"""Exact evaluation of a two-action, two-state decision table."""
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
CLASSES = ('full', 'additive', 'no_gain', 'no_cue_update', 'no_state_update',
           'no_state_action', 'no_cue_action')
EVALUATIONS = ('fair', 'persistent', 'flip10', 'flip25', 'mask', 'shuffled')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def draws(domain, index):
    # 32-bit uniform draws, independent namespaces for every schedule.
    j = 0
    while True:
        digest = sha256(f'd2.bit.v1/{domain}/{index}/{j}'.encode('ascii')).digest()
        for k in range(0, 32, 4):
            yield int.from_bytes(digest[k:k+4], 'big')
        j += 1


def below(stream, n):
    limit = (1 << 32) // n * n
    while True:
        x = next(stream)
        if x < limit:
            return x % n


def schedules(domain):
    """The two polarities share every random input. Each starts cold."""
    train = domain == 'training'
    require(train or domain in EVALUATIONS, 'schedule domain')
    for index in range(16 if train else 128):
        stream = draws(domain, index)
        start, choices = (16, 16) if train else (17, 31) if domain == "mask" else (11, 37)
        sizes = [start + below(stream, choices) for _ in range(3)]
        both = ([], [])
        cue = None
        for phase, size in enumerate(sizes):
            for tick in range(size):
                if cue is not None and domain == 'persistent':
                    cue ^= int(below(stream, 100) >= 85)
                else:
                    cue = below(stream, 2)
                source = below(stream, 2) if domain == 'shuffled' else cue
                flip = below(stream, 100) < {'flip10': 10, 'flip25': 25}.get(domain, 0)
                mask = domain == 'mask' and 8 <= tick < 17
                for sign, lifetime in enumerate(both):
                    target = sign ^ (phase & 1)
                    lifetime.append((cue, int(source == target) ^ flip, mask,
                                     int(cue == target), phase, tick))
        yield from both


def uniform_on(value, length, bit):
    return all((value >> i & 1) == (value >> (i ^ bit) & 1) for i in range(length))


def eligible(a, t):
    return (True, a not in (6, 9), uniform_on(t, 8, 1),
            uniform_on(t, 8, 2), uniform_on(t, 8, 4),
            uniform_on(a, 4, 2), uniform_on(a, 4, 1))


def objective(code, training):
    # Precompute the four physical possibilities from each state. Only the
    # energy ledger is visible to selection. 'good' reaches T via gain alone.
    a, t = divmod(code, 256)
    table = []
    for state in (0, 1):
        outcomes = []
        for x in range(4):
            i = state * 2 + x // 2
            gather = (a >> i) & 1
            delta = -1 + gather * (12 * (x % 2) - 7)
            outcomes.append(((t >> (2*i + int(delta > 0))) & 1, delta))
        table.append(outcomes)
    total = 0
    for series in training:
        state = 0
        for x in series:
            state, delta = table[state][x]
            total += delta
    return total


def optimize():
    training = [[2*c + g for c, g, *_ in row] for row in schedules('training')]
    scores = [objective(code, training) for code in range(4096)]
    subsets = {name: [] for name in CLASSES}
    for code in range(4096):
        for name, flag in zip(CLASSES, eligible(*divmod(code, 256)), strict=True):
            if flag:
                subsets[name].append(code)
    winners = {}
    for name, codes in subsets.items():
        best = max(map(scores.__getitem__, codes))
        tied = [code for code in codes if scores[code] == best]
        a, t = divmod(tied[0], 256)
        winners[name] = dict(A=a, T=t, net=best, optima=len(tied),
                             codes=len(codes), ticks=sum(map(len, training)))
    return scores, winners


def choice(winners):
    return {name: {k: winners[name][k] for k in ('A', 'T')}
            for name in ('full', 'additive')}


if __name__ == '__main__':
    scores, winners = optimize()
    selected = choice(winners)
    file = HERE/'selected.json'
    if not file.exists():
        with file.open('x') as out:
            out.write(json.dumps(selected, indent=2)+'\n')
    require(json.loads(file.read_text()) == selected, 'unexpected choice')
    for name, entry in winners.items():
        print(name, entry)
