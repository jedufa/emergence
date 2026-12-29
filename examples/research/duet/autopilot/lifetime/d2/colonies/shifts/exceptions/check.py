"""Independent scalar replay of the two frozen endpoints from the raw table."""
from itertools import product
from random import Random


def markets(seed=7312901):
    # A record gives the bit index and the energy payment if harvested.
    rng = Random(seed)
    for _ in range(64):
        good = rng.randrange(2)
        switch = rng.randrange(2)
        life = []
        for block in range(33):
            exception = False
            if block:
                life.extend([(1, -10)] * (6 + rng.randrange(4)))
                switch ^= rng.randrange(16) == 0
                exception = rng.randrange(8) == 0
                good ^= switch
            for offer in range(12 if block else 8):
                item = rng.randrange(2)
                pays = (item == good) ^ (exception and offer == 0)
                life.append((2 * item, 6 if pays else -10))
        yield tuple(life)


LIVES = tuple(markets())


def value(g, lives=LIVES):
    total = 0
    for life in lives:
        row, energy = 0, 64
        for bit, payoff in life:
            takes = (g[row] >> bit) & 1
            energy += payoff if takes else -1
            if energy <= 0:
                break
            row = g[8 + 6 * row + 2 * bit + int(takes and payoff > 0)]
        total += energy - 64
    return total


def solves(g, initial, rule, duration, probe, test, changed):
    # Bits 0 and 2 address the negative and positive cue. Bit 1 is blank.
    # After four old-rule gaps the predicted good bit is again initial.
    row, energy = 0, 64

    def choose(bit, paying):
        nonlocal row, energy
        action = bool(g[row] & (1 << bit))
        gain = action and bit == paying
        energy += (6 if gain else -10) if action else -1
        if energy > 0:
            row = g[8 + 6 * row + 2 * bit + gain]
        return action

    for block in range(4):
        paying = initial ^ (rule if block % 2 else 0)
        for bit in (0, 2) * 4:
            choose(bit, paying)
            if energy <= 0:
                return False
        for _ in range(duration):
            choose(1, -1)
            if energy <= 0:
                return False
    if not choose(initial, 2 - initial) or energy <= 0:
        return False

    current = 2 - initial if changed else initial
    sampled = False
    for bit in (probe, 2 - probe):
        sampled |= choose(bit, current)
        if energy <= 0:
            return False
    if not sampled:
        return False

    # The fifth gap brings both signs together. The sixth separates them.
    for index, paying in enumerate((current, initial ^ rule, current)):
        if index:
            for _ in range(duration):
                choose(1, -1)
                if energy <= 0:
                    return False
        for bit in (test, 2 - test):
            if energy <= 0 or choose(bit, paying) != (bit == paying):
                return False
    return True


def scores(code, lives=LIVES):
    """Return summed net energy on the 64 lives and the paired pass count."""
    if code == '-':
        return 0, 0
    if len(code) != 56 or any(c not in '01234567' for c in code):
        raise ValueError('bad table')
    g = tuple(map(int, code))
    bits = (0, 2)
    cases = product(bits, bits, range(6, 10), bits, bits)
    passed = sum(solves(g, *case, False) and solves(g, *case, True) for case in cases)
    return value(g, lives), passed


def audit(folder, repeat=False):
    from .generate import IDS, REPEAT
    lives = tuple(markets(7312902)) if repeat else LIVES
    from .ledger import read
    rows = read(folder, REPEAT if repeat else IDS)
    replayed = {r['code']: None for r in rows.values()}
    for code in replayed:
        replayed[code] = scores(code,lives)
    return {key: replayed[r['code']] for key, r in rows.items()}


if __name__ == '__main__':
    from argparse import ArgumentParser
    import json
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder')
    parser.add_argument('--repeat',action='store_true')
    args = parser.parse_args()
    results = audit(args.folder,args.repeat)
    print(json.dumps([[i, n, *results[i, n]] for i, n in sorted(results)]))
