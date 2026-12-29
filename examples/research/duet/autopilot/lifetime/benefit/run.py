"""Check the frozen comparison using only public living-study counters."""
from collections import Counter
import csv
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).parent
PLAN = '6f0542ddc1f64d65679103787a1e6c9622d18d1eb8534ebf04e91132ede112ce'
RECEIPT = 'd165bcdfbf3ddfcd480979ec29086839045654a829d5a7d505c1c579ab37585b'
STOCKS = ('32', 'abundant', '8', '16', '64')
ARMS = ('switch', 'reset', 'sham', 'steady', 'scrambled', 'neutral')
FAMILIES = ('level', 'order')
SIGNS = (-1, 1)
METRICS = ('ticks', 'alive', 'correct', 'correct1', 'correct2', 'net')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, expected):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == expected, 'digest mismatch ' + path.name)
    return raw.decode('ascii' if path.suffix == '.csv' else 'utf8')


def decode(text):
    strings = {'stock', 'arm', 'family', 'status', 'trace_sha256', 'energy_band'}
    return [{k: int(v) if k not in strings and v != '' else v for k, v in row.items()}
            for row in csv.DictReader(io.StringIO(text))]


def audit(row, origin):
    ticks, end, death = row['ticks'], origin['horizon'], row['deaths']
    check(0 <= ticks <= end and (ticks > 0) == (origin['status'] == 'exposed'), 'exposure')
    check(death in (0, 1) and death == max(row['energy_deaths'], row['health_deaths'])
          and (not ticks or ticks == end or death), 'death or truncation')
    check(row['earned'] - row['lost'] - row['activity'] - row['upkeep'] - row['movement']
          == row['net'], 'energy ledger')
    if not ticks:
        check(not any(row[k] for k in ('deaths', 'earned', 'lost', 'activity', 'upkeep',
                                       'movement', 'net')), 'absent body')
    else:
        check(row['earned'] + row['lost'] == origin['uptake'] * row['gather']
              and (origin['energy'] + row['net'] <= 0) == row['energy_deaths'], 'energy balance')
    for i, t in enumerate((0, origin['first'], origin['second'])):
        n = min(16, max(0, ticks - t))
        check(n == row[f'live{i}'] and 0 <= row[f'correct{i}'] <= n, 'window coverage')


def index(origins, branches):
    samples = {(o['seed'], o['uid']): o for o in origins if o['status'] != 'lost'}
    copies = {}
    for row in branches:
        identity = row['seed'], row['uid']
        key = (*identity, row['stock'], row['polarity'], row['arm'])
        check(identity in samples and key not in copies, 'unassigned or duplicate copy')
        audit(row, samples[identity])
        copies[key] = row
    keys = [(*person, stock, sign) for person, stock, sign in product(samples, STOCKS, SIGNS)]
    check(set(copies) == {(*k, arm) for k, arm in product(keys, ARMS)}, 'copy coverage')
    for k in keys:
        left, right = copies[(*k, 'switch')], copies[(*k, 'sham')]
        check(left['arm_split'] == '' and dict(left, arm='sham') == right, 'sham mismatch')
    return copies


def observe(origin, copies, stock, sign, arm):
    if origin['status'] == 'lost':
        return dict.fromkeys(METRICS, 0)
    row = copies[origin['seed'], origin['uid'], stock, sign, arm]
    alive = origin['status'] == 'exposed' and row['ticks'] == origin['horizon'] and not row['deaths']
    return dict(ticks=row['ticks'], alive=int(alive), correct=row['correct1'] + row['correct2'],
                correct1=row['correct1'], correct2=row['correct2'], net=row['net'])


def contrast(pairs):
    """Sum the copies equally within each origin before counting signs or dropping an origin."""
    switch = sum(a for a, _ in pairs)
    reset = sum(b for _, b in pairs)
    effects = [a - b for a, b in pairs]
    lo, hi = min(effects), max(effects)
    delta = switch - reset
    return dict(origins=len(effects), switch=switch, reset=reset, delta=delta,
                wins=sum(d > 0 for d in effects), losses=sum(d < 0 for d in effects),
                ties=effects.count(0), minimum=lo, minimum_count=effects.count(lo),
                maximum=hi, maximum_count=effects.count(hi),
                omit_max=delta-hi, omit_min=delta-lo)


def rows(origins, copies):
    for stock in STOCKS:
        values = {(o['seed'], p, a): observe(o, copies, stock, p, a)
                  for o, p, a in product(origins, SIGNS, ('switch', 'reset'))}
        for family in ('all', *FAMILIES):
            group = [o for o in origins if family == 'all' or o['family'] == family]
            for cohort in ('assigned', 'entrants'):
                seeds = [o['seed'] for o in group if cohort == 'assigned' or o['status'] == 'exposed']
                for polarity, signs in [('both', SIGNS), ('minus', (-1,)), ('plus', (1,))]:
                    for metric in METRICS:
                        pairs = [tuple(sum(values[s, p, a][metric] for p in signs)
                                       for a in ('switch', 'reset')) for s in seeds]
                        yield dict(stock=stock, family=family, cohort=cohort, polarity=polarity,
                                   measure=metric, **contrast(pairs))


def assess(table, stock):
    lookup = {(r['measure'], r['family'], r['polarity']): r for r in table
              if r['stock'] == stock and r['cohort'] == 'assigned'}
    pooled = {m: lookup[m, 'all', 'both'] for m in METRICS}
    positive = {}
    for m, r in pooled.items():
        if r['delta'] > 0:
            positive[m] = dict(more_wins=r['wins'] > r['losses'], omit_max=r['omit_max'] > 0,
                               both_families=all(lookup[m, f, 'both']['delta'] > 0 for f in FAMILIES),
                               both_polarities=all(lookup[m, 'all', p]['delta'] > 0
                                                   for p in ('minus', 'plus')))
    return dict(more_ticks_without_fewer_survivors=pooled['ticks']['delta'] > 0
                and pooled['alive']['delta'] >= 0,
                more_correct=pooled['correct']['delta'] > 0, positive_checks=positive)


def load(here=HERE):
    data = here.parent/'living'/'data'
    read(here/'PLAN.md', PLAN)
    source = json.loads(read(data/'results.json', RECEIPT))
    inputs = {k: source['sha256'][k] for k in ('origins.csv', 'branches.csv')}
    origins, branches = [decode(read(data/k, v)) for k, v in inputs.items()]
    counts = {f: Counter(o['status'] for o in origins if o['family'] == f) for f in FAMILIES}
    check(len(origins) == len({o['seed'] for o in origins}) == 512
          and all(sum(v.values()) == 256 for v in counts.values())
          and Counter(o['status'] for o in origins) == dict(lost=384, entry_loss=2, exposed=126),
          'origin coverage')
    return origins, index(origins, branches), counts, inputs


def encode(table):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(table)
    return stream.getvalue().encode('ascii')


def render(here=HERE):
    origins, copies, counts, inputs = load(here)
    table = list(rows(origins, copies))
    raw = encode(table)
    report = dict(plan_sha256=PLAN, living_receipt_sha256=RECEIPT, inputs=inputs,
                  origins=counts, ledgers=len(copies), sham_pairs=len(copies)//len(ARMS),
                  paired_sha256=sha256(raw).hexdigest(), primary='32',
                  checks={s: assess(table, s) for s in STOCKS})
    return {'paired.csv': raw, 'results.json': (json.dumps(report, indent=2, sort_keys=True)+'\n').encode()}


if __name__ == '__main__':
    for name, body in render().items():
        check(body == (HERE/name).read_bytes(), 'aggregate drift ' + name)
    print('Paired outcomes and checks reproduced.')
