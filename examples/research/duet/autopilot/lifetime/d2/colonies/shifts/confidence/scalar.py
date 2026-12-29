"""Scalar cross-check of the frozen confidence primary endpoints.

Usage: python -B scalar.py RAW_CHUNK_DIRECTORY [--repeat] [--rich]
Stdout: id noise strict_mask sum_of_net_payments_in_64_lives
No project imports, generated results, or endpoint filters.
"""
import itertools
from pathlib import Path
import random
import sys


def draws(root,rich=False):
    results = {}
    for path in sorted(root.glob('*.txt')):
        with path.open('r', encoding='ascii') as handle:
            for record in handle:
                w = record.split()
                if w[0] != 'b' or w[4] != ('262144' if rich else '524288'):
                    continue
                key = (int(w[1]), int(w[2]))
                live, rank, code = int(w[7]), int(w[24]), w[25]
                if key in results or w[3] != '1' or key[1] not in range(3):
                    raise ValueError(f'Unexpected endpoint {key}')
                weights = [entry.split(',') for entry in w[26:]]
                if live != sum(int(count) for _, count in weights):
                    raise ValueError(f'Bad census size {key}')
                if live:
                    if not (0 <= rank < live and code in dict(weights)):
                        raise ValueError(f'Bad sample {key}')
                    if (len(code) != 56 or set(code) - set('01234567')
                            or set(code[:8]) & set('25')):
                        raise ValueError(f'Bad genome {key}')
                elif code != '-' or rank != -1:
                    raise ValueError(f'Bad empty pool {key}')
                results[key] = code
    if not results:
        raise ValueError('No endpoint records found')
    return sorted(results.items())


def new_lives(repeat=False):
    draw = random.Random(48019001+int(repeat)).randrange
    for _ in range(64):
        paying = (-1, 1)[draw(2)]
        life = []
        for n in range(224 if repeat else 192):
            if draw(512) < 16:
                paying *= -1
            actual = -paying if draw(8) == 0 else paying
            smell = (-1, 1)[draw(2)]
            life.append((smell, smell == actual))
            if n < (223 if repeat else 191) and draw(5) == 0:
                life.extend([(0, False)] * (1 + draw(6 if repeat else 5)))
        yield life


def decode(code, gain=6):
    # Look up payments and transitions for each cue and possible offer.
    # A refused paying offer still sends the non-rise observation.
    actions = [int(x) for x in code[:8]]
    targets = iter(map(int, code[8:]))
    lookup = []
    for flags in actions:
        row = {}
        for cue, bit in ((-1, 1), (0, 2), (1, 4)):
            lo, hi = next(targets), next(targets)
            if flags & bit:
                row[cue, False] = (-10, lo)
                row[cue, True] = (gain, hi)
            else:
                row[cue, False] = row[cue, True] = (-1, lo)
        lookup.append(row)
    return lookup


def total(table, lives):
    result = 0
    for life in lives:
        state = 0
        energy = 64
        for event in life:
            payment, state = table[state][event]
            energy += payment
            if energy <= 0:
                break
        result += energy - 64
    return result


def strict(table, s, prefix, gap):
    def prefers(state, desired):
        # Query both hypothetical choices from exactly the same state.
        return (table[state][desired, True][0] > 0 and
                table[state][-desired, True][0] == -1)

    balances = []
    for strong, pattern in ((True, 'GGGLGG'), (False, 'GGGGLG')):
        state, energy = 0, 64
        if prefix:
            amount, state = table[state][-s, False]
            energy += amount
        for symbol in pattern:
            amount, state = table[state][s, symbol == 'G']
            if amount == -1:
                return False
            energy += amount
            if energy <= 0:
                return False
            for _ in range(gap):
                amount, state = table[state][0, False]
                energy += amount
                if energy <= 0:
                    return False
        balances.append(energy)
        if not prefers(state, s):
            return False
        gain, rewarded = table[state][s, True]
        loss, penalized = table[state][s, False]
        if not (gain > 0 and loss == -10 and energy + loss > 0):
            return False
        if not prefers(rewarded, s) or not prefers(penalized, s if strong else -s):
            return False
        if strong:
            again, twice = table[penalized][s, False]
            if again != -10 or energy + loss + again <= 0 or not prefers(twice, -s):
                return False
    return balances[0] == balances[1]


def mask(table):
    cases = itertools.product((-1, 1), (False, True), (0, 2, 5))
    return sum(1 << bit for bit, args in enumerate(cases) if strict(table, *args))


def main(folder, repeat=False, rich=False):
    lives = tuple(new_lives(repeat))
    for (number, noise), code in draws(folder, rich):
        if code == '-':
            print(number, noise, 0, 0)
        else:
            table = decode(code, 9 if rich else 6)
            print(number, noise, mask(table), total(table, lives))


if __name__ == '__main__':
    main(Path(sys.argv[1]), "--repeat" in sys.argv, "--rich" in sys.argv)
