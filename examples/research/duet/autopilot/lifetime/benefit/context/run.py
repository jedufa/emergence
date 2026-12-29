"""Measure the immediate effect of replacing pre-switch observations."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from ...living import measure, run as living
from . import probe

n, check = probe.native, probe.check
HERE = Path(__file__).resolve().parent


def count(table, key, seed, correct, obs):
    for mode, (action, unique) in obs.items():
        cell = table[(*key, mode)][seed]
        cell['n'] += 1
        cell['unique'] += int(unique)
        cell['correct'] += int(action == correct)
        cell['actual'] += int(action == obs['actual'][0])
        cell['reset'] += int(action == obs['reset'][0])
        cell['neither'] += int(action not in (obs['reset'][0], obs['actual'][0]))
        cell['delta'] += int(action == correct) - int(obs['reset'][0] == correct)


def summarize(key, by_seed):
    stock, polarity, scope, mode = key
    total = Counter()
    for c in by_seed.values():
        total.update(c)
    margin = 2*total['actual']-total['n']
    biggest = max([0]+[2*c['actual']-c['n'] for c in by_seed.values()])
    if scope == 'first':
        check(total['actual']+total['reset']+total['neither'] == total['n'],
              'overlap at first disagreement')
    return dict(stock=stock, polarity=polarity, scope=scope, mode=mode,
                origins=len(by_seed), positions=total['n'], unique=total['unique'],
                factual_matches=total['actual'], reset_matches=total['reset'],
                neither=total['neither'], correct=total['correct'],
                delta_vs_reset=total['delta'], matches_minus_misses=margin,
                omit_one_min=margin-biggest)


def replay(work):
    _, selected, _ = n.assignments()
    def load(file):
        return living.decode((living.DATA/file).read_bytes())
    origins = {r['seed']: r for r in load('origins.csv')}
    expected = {(r['seed'], r['stock'], r['polarity']): r['arm_split']
                for r in load('branches.csv') if r['arm'] == 'reset'}
    table = defaultdict(lambda: defaultdict(Counter))
    seen, changes = set(), 0
    for archive in selected:
        seed = archive['seed']
        digest, raw = n.read(work/'main', archive)
        check(digest == origins[seed]['trace_sha256'] == n.read(work/'alt', archive)[0],
              'missing archived or second-build agreement')
        traces = {}
        for person, row, trace in measure.probe(archive, raw):
            if row['arm'] in ('switch', 'reset'):
                traces[row['stock'], row['polarity'], row['arm']] = trace
        if person is None:
            check(not any(traces.values()), "unexpected path for lost subject")
            check(origins[seed]['status'] == 'entry_loss', 'unrecorded loss')
            continue
        check(len(traces) == 20 and origins[seed]['status'] == 'exposed', 'incomplete paths')
        bounds = origins[seed]['first'], origins[seed]['second']
        for stock in n.STOCKS:
            for pol in (-1, 1):
                key = seed, stock, pol
                check(key not in seen, 'duplicate subject')
                seen.add(key)
                first = ''
                x, y = (traces[stock, pol, arm] for arm in ('switch', 'reset'))
                for tick, split, window, good, answers in probe.choices(
                        archive['capture'], person, x, y, bounds):
                    scopes = []
                    if split:
                        first = tick
                        changes += 1
                        scopes.append('first')
                    if window:
                        scopes += ['window'+str(window), 'both']
                    for scope in scopes:
                        for sign in ('both', str(pol)):
                            count(table, (stock, sign, scope), seed, good, answers)
                check(expected[key] == first, 'first split mismatch')
    check(len(origins) == 512 and len(seen) == 1260 and len(expected) == 1280
          and changes == 157, 'changed population or comparisons')
    output = [summarize(k, v) for k, v in sorted(table.items())]
    validate(output)
    return living.table(output)


def validate(rows):
    index = {(r['stock'], str(r['polarity']), r['scope'], r['mode']): r for r in rows}
    check(len(rows) == len(index) == len(n.STOCKS)*3*4*len(probe.MODES), 'coverage')
    for (stock, sign, scope, mode), r in index.items():
        actual = index[stock, sign, scope, 'actual']
        reset = index[stock, sign, scope, 'reset']
        size = r['positions']
        check(size == actual['positions'] == actual['factual_matches'] == reset['reset_matches']
              and actual['reset_matches'] == reset['factual_matches']
              and 0 <= r['unique'] <= size and 0 <= r['correct'] <= size
              and r['delta_vs_reset'] == r['correct'] - reset['correct'], 'inconsistent scores')
        for field in ('positions', 'unique', 'factual_matches', 'reset_matches', 'neither',
                      'correct', 'delta_vs_reset', 'matches_minus_misses'):
            if sign == 'both':
                check(r[field] == sum(index[stock, s, scope, mode][field] for s in ('-1', '1')),
                      'polarity reduction')
            if scope == 'both':
                check(r[field] == sum(index[stock, sign, w, mode][field]
                      for w in ('window1', 'window2')), 'window reduction')
    check(sum(index[s, 'both', 'first', 'actual']['positions'] for s in n.STOCKS) == 157,
          'first differences')
    return index['32', 'both', 'first', 'flat']


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    file = HERE/'results.csv'
    if args.work:
        payload = replay(args.work)
        if args.record:
            with file.open('xb') as f:
                f.write(payload)
        check(file.read_bytes() == payload, 'controller reconstruction drift')
    else:
        check(not args.record, 'record needs histories')
    with file.open() as f:
        labels = {"stock", "polarity", "scope", "mode"}
        rows = [{k: v if k in labels else int(v) for k, v in row.items()}
                for row in csv.DictReader(f)]
    print(validate(rows))
