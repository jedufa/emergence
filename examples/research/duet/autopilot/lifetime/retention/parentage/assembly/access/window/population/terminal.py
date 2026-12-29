"""Exploratory proof for the one event left open by the registered reduction."""
import argparse
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path

from . import reduced as r

HERE = Path(__file__).parent
PRIOR = 'f6902ff125112d517653b7824390e6bae745c040758bfe8b47349a529135359f'
check = r.check


def signed_permutations(left, right):
    """Apply the same signed change of coordinates to the input, recurrence and votes."""
    if len(left) != len(right):
        return 0, 0
    n = len(left)
    dense = [links + (0,)*(n-len(links)) for _, links, _ in left]
    target = tuple((sensor, links+(0,)*(n-len(links)), votes) for sensor, links, votes in right)
    tested = matches = 0
    for order in permutations(range(n)):
        for flips in product((-1, 1), repeat=n):
            tested += 1
            transformed = tuple((s*left[i][0], tuple(s*t*dense[i][j] for j, t in zip(order, flips)),
                                 tuple(s*w for w in left[i][2])) for i, s in zip(order, flips))
            matches += transformed == target
    return tested, matches


def synchrony(rows):
    """Group rows whose updates are identical or opposite under the same grouping."""
    groups = [0]*len(rows)
    for _ in range(len(rows)+2):
        names, new = {}, []
        for sensor, links, _ in rows:
            terms = [sensor]+[0]*max(map(abs, groups), default=0)
            for g, w in zip(groups, links):
                if g:
                    terms[abs(g)] += r.richer.sign(g)*w
            direction = next((r.richer.sign(w) for w in terms if w), 0)
            key = tuple(direction*w for w in terms)
            new.append(direction*names.setdefault(key, len(names)+1) if direction else 0)
        if new == groups:
            return tuple(groups)
        groups = new
    raise ValueError('synchronous grouping did not stabilize')


def certificate(left, right):
    """Exact structural conditions used by the positive-input induction in TERMINAL.md."""
    check(len(left) == len(right) == 5 and left[:-1] == right[:-1], 'shared prefix')
    check(all(len(row[1]) == i+1 for i, row in enumerate(left)), 'outgoing terminal link')
    check(left[0][:2] == (1, (0,)), 'first row must store the last clipped input')
    check(left[-1][:2] == (-1, (0, 0, 0, 0, 0))
          and right[-1][:2] == (-1, (-1, 0, 0, 0, 0)), 'terminal equation')
    check(left[-1][2] == right[-1][2] and any(left[-1][2]), 'relative terminal votes')
    # For E>0, both -E and -E-old_first are negative since old_first >= 0.
    # Neither last value enters any subsequent state. Only its sign enters the motors.
    return True


def compute(work, observations):
    check(sha256((r.HERE/'reduced.json').read_bytes()).hexdigest() == PRIOR, 'prior result drift')
    remaining = [(p, prior) for _, p, prior in r.candidates(work, observations)
                 if r.decision(p, prior)[0] == 'open']
    check(len(remaining) == 1 and len(remaining[0][1]) == 1, 'open comparison changed')
    p, (q,) = remaining[0]
    a, b = [r.trim(r.richer.coefficients(k)) for k in (p, q)]
    tested, found = signed_permutations(a, b)
    grouped = [len(set(map(abs, synchrony(rows)))-{0}) for rows in (a, b)]
    certified = certificate(a, b)
    word = (1, 0)
    # This boundary probe deliberately leaves the strictly positive input domain.
    outcomes = []
    for k, rows in ((p, a), (q, b)):
        h = (0,)*len(rows)
        for x in word:
            h = r.richer.extend(rows, h, x)
        scores = r.richer.motor(rows, h)
        check(scores == r.dense(k, word), 'independent control disagreement')
        outcomes.append(scores)
    check(tuple(x-y for x, y in zip(*outcomes)) == a[-1][2], 'zero-input control')
    return dict(scope='exploratory positive-input proof', reduced_sha256=PRIOR,
                signed_permutations=tested, signed_matches=found, synchronous_rows=grouped,
                certified_positive=certified, control=word, control_difference=a[-1][2])


def render(work, observations):
    return (json.dumps(compute(work, observations), indent=2, sort_keys=True)+'\n').encode()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--observations', type=Path, required=True)
    args = cli.parse_args()
    check(render(args.work, args.observations) == (HERE/'terminal.json').read_bytes(), 'terminal drift')
    print('Positive-input proof and zero-input control verified.')
