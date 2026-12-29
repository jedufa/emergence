"""Reproduce the aggregate chronology, optionally starting from both historical replays."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path

from ...living import native, reset
from .. import exposure, run as paired
from . import chronology as c

HERE = Path(__file__).parent
PLAN = '226eaf4cf426de7aa630bacecd576429617a51f21b788be6df016cd1112f59c8'
check = paired.check
COUNT = ('common switch_moves reset_moves switch_only reset_only switch_only_hits reset_only_hits switch_shared_hits '
         'reset_shared_hits boundary first_gain first_loss first_miss later_gain later_loss '
         'later_miss same_action move_gain move_loss attack_gain attack_loss food_gain food_loss').split()


def decode(raw, columns):
    out = Counter()
    integers = {'sign', 'good', 'switch_action', 'reset_action', 'effect'}
    for row in csv.DictReader(io.StringIO(raw.decode('ascii'))):
        k = tuple(int(row[n]) if n in integers else row[n] for n in columns)
        check(k not in out and int(row['count']) > 0, 'invalid frequency')
        out[k] = int(row['count'])
    return out


def encode(data, columns):
    rows = []
    for key, n in sorted(data.items()):
        row = dict(zip(columns, key, strict=True), count=n)
        if columns == c.EVENT:
            target = 5*row['good']
            row['correct_delta'] = n*(int(row['switch_action'] == target)-int(row['reset_action'] == target))
        rows.append(row)
    return paired.encode(rows)


def expected_first(origins):
    """The original first differences independently fix the choices, dates and food signs."""
    records = Counter()
    people = {o['seed']: o for o in origins}
    with reset.DETAIL.open(encoding='ascii') as f:
        for row in csv.DictReader(f):
            o = people[int(row['seed'])]
            t, p = int(row['first']), int(row['polarity'])
            cue = native.e.schedule(o['seed'])[3][t][0]
            good = int(cue == (-p if o['first'] <= t < o['second'] else p))
            window = c.window(t, o['first'], o['second'])
            stage = 'boundary' if int(row['boundary']) else 'first'
            records[row['stock'], o['family'], p, window, stage, good,
                    int(row['reset_action']), int(row['action'])] += 1
    return records


def increment(out, stage, good, r, s, n):
    """Direction is intact minus reset. The missing-action sentinel cannot score a hit."""
    check(0 <= good <= 1 and -1 <= r < 7 and -1 <= s < 7, 'event domain')
    check((stage == 'switch_only') == (r == -1) and (stage == 'reset_only') == (s == -1),
          'missing action')
    target = 5*good
    if min(r, s) < 0:
        out[stage] += n
        out[stage+'_hits'] += n*(target in (r, s))
        return
    check(stage in ('prefix', 'boundary', 'first', 'later'), 'unknown stage')
    check(stage != 'prefix' or r == s, 'changed prefix')
    check(stage not in ('first', 'boundary') or r != s, 'false disagreement')
    out['common'] += n
    out['switch_moves'] += n*(1 <= s <= 4)
    out['reset_moves'] += n*(1 <= r <= 4)
    out['switch_shared_hits'] += n*(s == target)
    out['reset_shared_hits'] += n*(r == target)
    if r == s:
        out['same_action'] += n
        return
    out['boundary'] += n*(stage == 'boundary')
    direction = 'gain' if s == target else 'loss' if r == target else 'miss'
    out[('later_' if stage == 'later' else 'first_')+direction] += n
    if direction != 'miss':
        wrong = s if r == target else r
        group = 'move' if 1 <= wrong <= 4 else 'attack' if wrong == 6 else 'food'
        out[group+'_'+direction] += n


def summarize(transitions, origins, copies):
    groups, observed, expected = (defaultdict(Counter) for _ in range(3))
    first = Counter()
    for key, n in transitions.items():
        stock, family, p, window, stage, good, r, s = key
        check(stock in paired.STOCKS and family in paired.FAMILIES and p in paired.SIGNS
              and window in c.WINDOWS[:-1], 'event key')
        if window == 'initial':
            check(stage == 'prefix', 'split before a reset')
        if stage in ('first', 'boundary'):
            first[key] = n
        for arm, action in [('switch', s), ('reset', r)]:
            if action < 0:
                continue
            row = observed[stock, family, p, arm]
            row['ticks'] += n
            row[('rest', 'moves', 'moves', 'moves', 'moves', 'gather', 'attack')[action]] += n
            if window in ('1', '2'):
                row['live'+window] += n
                row['correct'+window] += n*(action == 5*good)
        increment(groups[stock, family, p, window], stage, good, r, s, n)
    check(first == expected_first(origins), 'published first choices')
    by_seed = {o['seed']: o['family'] for o in origins}
    for (seed, _, stock, p, arm), row in copies.items():
        if arm in ('switch', 'reset'):
            stats = expected[stock, by_seed[seed], p, arm]
            for k in ('ticks', 'rest', 'moves', 'gather', 'attack', 'live1', 'correct1', 'live2', 'correct2'):
                stats[k] += row[k]
    check(expected == observed, 'living action or window totals')
    return groups


def metrics(values, counts):
    out = {k: values[k] for k in COUNT}
    for name in ('first', 'later', 'move', 'food', 'attack'):
        out[name+'_net'] = out[name+'_gain'] - out[name+'_loss']
    shared = out['switch_shared_hits']-out['reset_shared_hits']
    check(shared == out['first_net']+out['later_net'] == out['move_net']+out['food_net']+out['attack_net']
          == sum(d*n for d, n in counts.items()), 'net disagreement')
    check(out['common'] == out['same_action']+sum(out[t+'_'+k] for t in ('first', 'later')
                                                  for k in ('gain', 'loss', 'miss')), 'transition total')
    out.update(shared_delta=shared, delta=shared+out['switch_only_hits']-out['reset_only_hits'],
               wins=sum(n for d, n in counts.items() if d > 0),
               losses=sum(n for d, n in counts.items() if d < 0), ties=counts[0],
               omit_max=shared-max(counts), omit_min=shared-min(counts))
    return out


def totals(groups, histogram, origins, bounds):
    cells = defaultdict(Counter)
    for (stock, family, label, window, effect), n in histogram.items():
        check(stock in paired.STOCKS and family in paired.FAMILIES and label in c.SIGNS
              and window in c.WINDOWS, 'histogram key')
        cells[stock, family, label, window][effect] += n
    result = []
    for stock, family, label, window in product(paired.STOCKS, ('all', *paired.FAMILIES), c.SIGNS, c.WINDOWS):
        families = paired.FAMILIES if family == 'all' else [family]
        windows = ('1', '2') if window == 'both' else [window]
        people = [o for o in origins if o['family'] in families]
        stats, counts = Counter(), Counter()
        for f in families:
            counts.update(cells[stock, f, label, window])
            for p, w in product(c.SIGNS[label], windows):
                stats.update(groups[stock, f, p, w])
        check(sum(counts.values()) == len(people)
              and counts[0] >= sum(o['status'] != 'exposed' for o in people), 'assigned denominator')
        row = dict(stock=stock, family=family, polarity=label, window=window, assigned=len(people),
                   entrants=sum(o['status'] == 'exposed' for o in people), **metrics(stats, counts))
        if window in ('1', '2', 'both'):
            bound = bounds[stock, family, label, window]
            check(all(row[k] == int(bound[k]) for k in ('entrants', 'common', 'switch_only', 'reset_only', 'delta'))
                  and int(bound['low']) <= row['shared_delta'] <= int(bound['high'])
                  and int(bound['omit_one_low']) <= row['omit_max'] <= row['omit_min'] <= int(bound['omit_one_high']),
                  'exposure bound or coverage')
        result.append(row)
    return result


def render(work=None):
    paired.read(paired.HERE/'paired'/'PLAN.md', PLAN)
    archives, selected, anchors = native.assignments()
    c.verify(work, archives, selected, anchors)
    for name, body in paired.render().items():
        check(body == (paired.HERE/name).read_bytes(), 'paired comparison drift')
    ranges = exposure.render()
    check(ranges == (paired.HERE/'exposure.csv').read_bytes(), 'bounds drift')
    bounds = {(r['stock'], r['family'], r['polarity'], r['window']): r
              for r in csv.DictReader(io.StringIO(ranges.decode('ascii')))}
    origins, copies, _, _ = paired.load()
    if work is not None:
        events, effects = c.recover(work, selected, origins, copies)
    else:
        events = decode((HERE/'events.csv').read_bytes(), c.EVENT)
        effects = decode((HERE/'effects.csv').read_bytes(), c.EFFECT)
    groups = summarize(events, origins, copies)
    table = totals(groups, effects, origins, bounds)
    data = {'events.csv': encode(events, c.EVENT), 'effects.csv': encode(effects, c.EFFECT),
            'totals.csv': paired.encode(table)}
    primary = {r['window']: r for r in table if (r['stock'], r['family'], r['polarity']) == ('32', 'all', 'both')}
    both = primary['both']
    report = dict(plan_sha256=PLAN, living_sha256=paired.RECEIPT, exposure_sha256=sha256(ranges).hexdigest(),
                  reset_sha256=sha256(reset.DETAIL.read_bytes()).hexdigest(),
                  sha256={k: sha256(v).hexdigest() for k, v in data.items()}, primary_stock='32',
                  positive_each_window=all(primary[k]['shared_delta'] > 0 for k in ('1', '2')),
                  positive_omit_any_origin=both['omit_max'] > 0,
                  move_majority_common=2*both['move_net'] > both['shared_delta'] > 0,
                  move_majority_scheduled=2*both['move_net'] > both['delta'] > 0)
    data['results.json'] = (json.dumps(report, sort_keys=True, indent=2)+'\n').encode()
    return data


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, help='existing external living replay with both full builds')
    args = cli.parse_args()
    for name, body in render(args.work).items():
        check(body == (HERE/name).read_bytes(), 'chronology drift '+name)
    print('Historical transcripts and aggregates agree.' if args.work else 'Public aggregates agree.')
