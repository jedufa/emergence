"""Recount the D5 pairing diagnostic without running a new world."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path

from ..ancestry.pedigree import check
from ..inheritance import run as choices
from ..transmission import analysis, run as transmission

HERE = Path(__file__).resolve().parent
PINS = {
    'PLAN.md': '120575896bf89742a138603e4866f91b0fcd0daf03b8e7b390f428ecc8dc3e83',
    '../transmission/data/results.json': 'a1e0eae637db05c84303d6e08c8528e65dce485091c9e5511dabd80ab8cface0',
    '../inheritance/data/summary.json': '68959ccbad4171340b65555bf58c33673a3b277ea235301f82bc0cf50184c56e',
}


def digest(raw):
    return sha256(raw).hexdigest()


def pair_key(pair):
    return tuple(sorted(pair))


def panel(pair):
    return analysis.signature(*pair_key(pair), 96)


def sign(x):
    return (x > 0) - (x < 0)


@lru_cache(maxsize=1024)
def decode(pair):
    """Build sparse row instructions directly from the two stored strings."""
    for token in pair:
        check(token.startswith('s') and set(token[1:]) <= set('0123456') and
              len(token)-1 in [n*(n+9) for n in range(7)], 'invalid strand')
    values = [int(x)+int(y)-6 for x, y in zip_longest(pair[0][1:], pair[1][1:], fillvalue='3')]
    rows, start = [], 0
    while start < len(values):
        n = len(rows)
        motors = values[start+2:start+9]
        # Include the diagonal in this historical recurrence build.
        sources = [(j, sign(values[start+9+2*j])) for j in range(n+1) if values[start+9+2*j]]
        rows.append((sign(values[start]), sources, motors))
        start += 10 + 2*n
    check(start == len(values), 'row layout')
    return rows


def replay(pair, trace):
    """Stop at the first differing winner, before consuming that choice's feedback."""
    rows = decode(pair)
    state = [0]*len(rows)
    for step, (action, energy, ordinary) in enumerate(trace, 1):
        scores = list(ordinary)
        for h, (_, _, weights) in zip(state, rows, strict=True):
            for i, weight in enumerate(weights):
                scores[i] += 96*sign(h)*weight
        winner = max(range(7), key=scores.__getitem__)
        if winner != action:
            return step
        state = [min(1023, max(-1023, sense*energy+sum(state[j]*w for j, w in edges)))
                 for sense, edges, _ in rows]
    return 0


def births(data):
    """Preserve donor order within every child. Canonicalize only for comparison."""
    pairs = {uid: (a, b) for uid, a, b in data['entry']}
    entry = {pair_key(p) for p in pairs.values()}
    responses = {panel(p) for p in entry}
    counts = dict(births=0, pair_diff=0, pair_absent=0, pair_both=0,
                  response_diff=0, response_absent=0, response_both=0)
    final = set(data['last'])
    endpoints = {}
    for uid, (x, y) in enumerate(data['donors'], data['first_child']):
        a, b = x//2, y//2
        check(a != b and a in pairs and b in pairs and uid not in pairs, 'invalid ancestry')
        left, right = pairs[a], pairs[b]
        child = pairs[uid] = (left[x % 2], right[y % 2])
        counts['births'] += 1
        for label, fn, originals in (('pair', pair_key, entry), ('response', panel, responses)):
            value = fn(child)
            differs = value not in (fn(left), fn(right))
            absent = value not in originals
            counts[label+'_diff'] += differs
            counts[label+'_absent'] += absent
            counts[label+'_both'] += differs and absent
        if uid in final:
            endpoints[uid] = (child, a, left, b, right)
    return counts, endpoints


def classify(uid, family, trace, no_entry):
    child, a, left, b, right = family
    differences = []
    for pair in (child, left, right):
        d = replay(pair, trace)
        check(d == choices.divergence(pair, trace), 'parental replay disagreement')
        check(not d or pair_key(child) != pair_key(pair), 'identical pair changed winner')
        differences.append(d)
    factual, first, second = differences
    check(factual == 0, 'factual mismatch')
    return dict(uid=uid, age=len(trace), parent_a=a, parent_b=b, width=len(decode(child)),
                width_a=len(decode(left)), width_b=len(decode(right)),
                pair_diff=int(pair_key(child) not in (pair_key(left), pair_key(right))),
                response_diff=int(panel(child) not in (panel(left), panel(right))),
                first_a=first, first_b=second, first_neither=max(first, second) if first and second else 0,
                no_entry=int(no_entry))


def endpoints(families):
    raw = (line for path in sorted(choices.DATA.glob('choices-*.txt'))
           for line in path.read_bytes().splitlines())
    previous = csv.DictReader((choices.DATA/'individuals.csv').read_text().splitlines())
    people = []
    for uid, line, member in zip(sorted(families), raw, previous, strict=True):
        identity, age, *values = map(int, line.split())
        check(identity == uid == int(member['uid']) and age == int(member['age']) and
              len(values) == 9*age, 'member coverage')
        trace = [(values[i], values[i+1], values[i+2:i+9]) for i in range(0, len(values), 9)]
        people.append(classify(uid, families[uid], trace, int(member['matching']) == 0))
    return people


def count(rows):
    both = sum(not r['first_a'] and not r['first_b'] for r in rows)
    neither = sum(r['first_neither'] > 0 for r in rows)
    return dict(exposed=len(rows), both=both, one=len(rows)-both-neither, neither=neither)


def summary(rows):
    exposed = [r for r in rows if r['age']]
    differences = [r for r in exposed if r['first_neither']]
    early = [r for r in exposed if r['age'] >= 16]
    out = dict(members=len(rows), unexposed=len(rows)-len(exposed), all=count(exposed),
               exposed16=len(early), neither_by16=sum(0 < r['first_neither'] <= 16 for r in early),
               first_case=differences[0] if differences else None,
               timings=sorted(r['first_neither'] for r in differences))
    for label, predicate in (
        ('no_entry', lambda r: r['no_entry']),
        ('pair_diff', lambda r: r['pair_diff']),
        ('response_diff', lambda r: r['response_diff']),
        ('equal_width', lambda r: r['width'] == r['width_a'] == r['width_b']),
    ):
        out[label] = {str(flag): count([r for r in exposed if predicate(r) == flag])
                      for flag in (0, 1)}
    return out


def generate(full=False):
    for name, value in PINS.items():
        check(digest((HERE/name).read_bytes()) == value, 'input drift '+name)
    history = transmission.verify()
    original = choices.verify(full=full)
    worlds, people = [], []
    for row in csv.DictReader((transmission.DATA/'worlds.csv').read_text().splitlines()):
        if row['cohort'] != 'births':
            continue
        seed = int(row['seed'])
        path = transmission.DATA/f'{seed}.json'
        raw = path.read_bytes()
        check(digest(raw) == history['hashes'][path.name], 'donation digest')
        counts, families = births(json.loads(raw))
        check((counts['births'], counts['pair_absent'], counts['response_absent']) ==
              tuple(int(row[k]) for k in ('members', 'members_new_pair', 'members_new_response')),
              'disagreement with entry census')
        worlds.append(dict(seed=seed, survived=int(row['survived']), **counts))
        if seed == original['seed']:
            check(digest(raw) == original['transmission'], 'wrong survivor')
            people = endpoints(families)
    check(len(worlds) == len({r['seed'] for r in worlds}) == history['worlds'] and
          sum(r['births'] for r in worlds) == history['births'], 'world coverage')
    check(len(people) == original['overall']['members'] and
          sum(r['no_entry'] for r in people) == original['overall']['unmatched'], 'choice coverage')
    tables = {'worlds.csv': choices.table(worlds), 'members.csv': choices.table(people)}
    report = dict(protocol='duet.pairing.v1', inputs=PINS, seed=original['seed'], endpoint=summary(people),
                  tables={k: digest(v) for k, v in tables.items()})
    tables['results.json'] = (json.dumps(report, sort_keys=True, indent=2)+'\n').encode()
    return tables


def verify(folder=HERE, *, record=False, full=False):
    tables = generate(full)
    for name, body in tables.items():
        if record:
            transmission.a.save(folder/name, body)
        check((folder/name).read_bytes() == body, 'output drift '+name)
    return json.loads(tables['results.json'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', action='store_true', help='save derived tables if absent')
    cli.add_argument('--full', action='store_true', help='also replay every older entry comparison')
    args = cli.parse_args()
    result = verify(record=args.record, full=args.full)
    print(result['endpoint']['all'])
