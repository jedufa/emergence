"""Remove rows irrelevant to the motor scores, then search the declared positive alphabet."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from . import history, richer
from .......reversal_review.observer import Controller

HERE = Path(__file__).parent
PLAN = 'ca822d982f4c03d835a5d135ba139e2dd784a76ce9e163d8ea6c174d31b590f3'
PRIOR = '194db7628db7d6d1436df8d8e8eb4e1eea599eb50bb9f34c879464894d4791fd'
ALPHABET = (1, 2, 12, 48, 84, 127, 256, 511, 1023)
LENGTH = 5
check = history.check


def trim(rows):
    """Retain the intersection of sensor reachability and reachability to a relative vote."""
    driven, audible = set(), set()
    for i, (drive, links, _) in enumerate(rows):
        if drive or any(links[j] for j in driven):
            driven.add(i)
    for i in reversed(range(len(rows))):
        if any(rows[i][2]) or any(rows[j][1][i] for j in audible):
            audible.add(i)
    keep = sorted(driven & audible)
    return tuple((rows[i][0], tuple(rows[i][1][j] for j in keep if j <= i), rows[i][2]) for i in keep)


def dense(pair, word):
    """Original, unpruned diploid reader. It computes all seven motor scores independently."""
    x, y = [list(history.analysis.decode(strand)) for strand in pair]
    net = Controller(x, y, [0]*7, 96)
    scores = net.choose(net.advance(net.zero, word))[2]
    return tuple(v-scores[0] for v in scores[1:])


def search(left, right):
    """Enumerate all words in shortlex order until the first different motor output."""
    frontier = [((), (0,)*len(left), (0,)*len(right))]
    tested = 0
    for depth in range(1, LENGTH+1):
        more = []
        for prefix, a, b in frontier:
            for energy in ALPHABET:
                x = richer.extend(left, a, energy)
                y = richer.extend(right, b, energy)
                tested += 1
                sx, sy = richer.motor(left, x), richer.motor(right, y)
                if sx != sy:
                    return tested, (prefix+(energy,), sx, sy)
                if depth < LENGTH:
                    more.append((prefix+(energy,), x, y))
        frontier = more
    check(tested == sum(len(ALPHABET)**k for k in range(1, LENGTH+1)), 'incomplete search')
    return tested, None


def candidates(work, observations):
    plan = Path(history.__file__).parent/'REDUCED.md'
    check(sha256(plan.read_bytes()).hexdigest() == PLAN, 'plan drift')
    prior = (richer.HERE/'richer.json').read_bytes()
    check(sha256(prior).hexdigest() == PRIOR, 'earlier results drift')
    record = history.load(work, observations)
    episodes, members = history.verify(record, record.signatures)

    @lru_cache(maxsize=None)
    def inspect(pair):
        rows = richer.coefficients(pair)
        return rows, richer.panel(rows)

    cases = []
    for group, signature, now, earlier, _ in richer.arrivals(record, episodes, members):
        check(len(now) == 1, 'unexpected mixed return in this archive')
        p, = now
        if p in earlier:
            continue
        rows, result = inspect(p)
        check(tuple(v for scores in result[3] for v in scores) == signature, 'short panel drift')
        if any(inspect(q)[0] == rows for q in earlier):
            continue
        check(all(inspect(q)[1] == result for q in earlier), 'earlier candidate mismatch')
        cases.append((group, p, tuple(sorted(earlier))))
    inspect.cache_clear()
    reference = json.loads(prior)['groups']
    check(len(cases) == reference['all']['best_match']['panel_only'] == 9, 'candidate count')
    for key in ('present_at_entry', 'absent_at_entry'):
        check(sum(g == key for g, _, _ in cases) == reference[key]['best_match']['panel_only'],
              'stratum count')
    return cases


def decision(p, prior):
    """An event separates only if a witness rules out every earlier candidate."""
    left = trim(richer.coefficients(p))
    others = [(q, trim(richer.coefficients(q))) for q in prior]
    equal = sum(left == rows for _, rows in others)
    if equal:
        return 'certified', equal, []
    trials = []
    for q, right in others:
        tested, witness = search(left, right)
        if witness:
            word, a, b = witness
            check(a == dense(p, word) and b == dense(q, word) and a != b,
                  'independent unpruned score mismatch')
        trials.append((tested, witness))
    return ('separated' if all(w for _, w in trials) else 'open'), 0, trials


def compute(work, observations):
    groups = {g: dict(certified=0, separated=0, open=0) for g in
              ('all', 'present_at_entry', 'absent_at_entry')}
    compared = matches = searched = words = 0
    hits = Counter()
    for group, p, previous in candidates(work, observations):
        outcome, equal, trials = decision(p, previous)
        groups[group][outcome] += 1
        groups['all'][outcome] += 1
        compared += len(previous)
        matches += equal
        searched += len(trials)
        for tested, witness in trials:
            words += tested
            if witness:
                hits[witness] += 1
    witnesses = [dict(readings=k[0], returning=k[1], prior=k[2], comparisons=v)
                 for k, v in sorted(hits.items())]
    return dict(plan_sha256=PLAN, richer_sha256=PRIOR, alphabet=ALPHABET, maximum_length=LENGTH,
                events=groups, candidate_comparisons=compared, equal_after_reduction=matches,
                searched=searched, words=words, witnesses=witnesses,
                any_certified=groups['all']['certified'] > 0, any_separated=groups['all']['separated'] > 0)


def render(work, observations):
    return (json.dumps(compute(work, observations), indent=2, sort_keys=True)+'\n').encode()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--observations', type=Path, required=True)
    args = cli.parse_args()
    check(render(args.work, args.observations) == (HERE/'reduced.json').read_bytes(), 'reduction drift')
    print('Reduced motor comparisons reproduced.')
