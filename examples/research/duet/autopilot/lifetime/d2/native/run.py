"""Verify the A0 fixed pilot, optionally crossing native snapshots and larger receipts."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ...living import run as living
from . import replay, scoring as s

HERE, check, e, n = replay.HERE, replay.check, replay.e, replay.n
ARMS = ('opposite', 'reset')
GROUPS = ('physical', *ARMS, *(a+'_'+k for a in ARMS for k in ('private', 'energy')))


def historical(work=None):
    archives, selected, anchors = n.assignments()
    files = ('main.sources', 'alt.sources', 'origins.csv', 'branches.csv', 'scent.csv', 'weights.csv')
    public = {key: (living.DATA/key).read_bytes() for key in files}
    report, outputs = living.verify(public, archives, anchors, True)
    check(all((living.DATA/k).read_bytes() == v for k, v in outputs.items()), 'living receipts')
    if work is not None:
        for mode in ('main', 'alt'):
            check((work/mode/'sources').read_bytes() == public[mode+'.sources'], 'private source drift')
    traces = {row['seed']: row['trace_sha256'] for row in living.decode(public['origins.csv'])
              if row['trace_sha256']}
    check(len(traces) == len(selected) == report['main'] == report['alternate'], 'trace coverage')
    return selected, traces, report


def recordings(work, selected, traces):
    for archive in selected:
        line, sections = n.read(work/'main', archive)
        other, _ = n.read(work/'alt', archive)
        check(line == other == traces[archive['seed']], 'recording mismatch')
        yield archive, {key: replay.measure.parse(body, archive) for key, body in sections.items()}


def compare(counts, arm, left, right, weights, motors, common):
    table = counts[arm]
    check(all(left[key] == right[key] for key in ('tick', 'uid', 'age', 'cue')), 'alignment')
    a, b = s.effective(left), s.effective(right)
    matched = a[1] == b[1]
    balance = left['before'] == right['before']
    raw_match = a == b and balance and all(
        left[k] == right[k] for k in ('site', 'health', 'fee', 'stock', 'features'))
    if common:
        check(a == b and balance, 'unexplained early divergence')
    table['contexts'] += 1
    table['matched_balance'] += balance
    table['matched_bin'] += matched
    table['matched_inputs'] += a == b
    table['matched_physical_fields'] += raw_match
    table['common_path'] += common
    table['state_differs'] += left['hidden'] != right['hidden']
    table['sign_differs'] += any(e.sign(x) != e.sign(y)
                                 for x, y in zip(left['hidden'], right['hidden'], strict=True))
    cases = s.readout(weights, motors, left, right)
    original, hidden, energy = cases
    observed = s.SCENTS.index(a[8])

    def effect(label, changed):
        return s.compare(counts[arm+'_'+label], original, changed, weights, observed, matched)

    private_changed = effect('private', hidden)
    energy_changed = effect('energy', energy)
    observed_change = s.winner(hidden[observed]) != left['action']
    split = left['action'] != right['action']
    check(a != b or observed_change == split, 'matched physical choices')
    table['both_changed'] += private_changed and energy_changed
    table['private_matched_balance'] += private_changed and balance
    table['private_matched_inputs'] += private_changed and a == b
    table['observed_matched_inputs'] += observed_change and a == b
    table['observed_matched_physical'] += observed_change and raw_match
    table['observed_matched_bin'] += observed_change and matched
    table['observed_matched_balance'] += observed_change and balance
    table['private_at_bound'] += private_changed and any(
        abs(x) == 1023 for state in (left, right) for x in state['hidden'])
    table['private_common_path'] += private_changed and common
    table['actual_split'] += split
    return cases


def person(archive, stocks, output=None):
    counts = {name: Counter() for name in GROUPS}
    check(tuple(stocks) == n.STOCKS, 'stock coverage')
    first = stocks['abundant']['person']
    for level, record in stocks.items():
        traces = e.audit(record, archive)
        check(record['person'] == first, 'entry drift')
        if first is None:
            continue
        if level != 'abundant':
            check(all(row[e.FIELDS.index('stock')] == int(level)
                      for row in record['fixtures']+record['steps']), 'fixed stock')
        weights, motors, genes = s.policy(archive, first)
        s.physical(counts['physical'], traces, genes)
        for sign in (-1, 1):
            left = traces[sign, 'switch']
            for reset, arm in enumerate(ARMS):
                right = traces[sign, 'reset'] if reset else traces[-sign, 'switch']
                common = True
                for t, (p, q) in enumerate(zip(left, right)):
                    cases = compare(counts, arm, p, q, weights, motors, common)
                    common &= p['action'] == q['action'] and p['intake'] == q['intake']
                    if output is not None:
                        stock = 0 if level == 'abundant' else int(level)
                        scores = [v for pair in cases for row in pair for v in (s.winner(row), *row)]
                        output.extend((f'cross {stock} {sign} {reset} {t} '+
                                       ' '.join(map(str, scores))+'\n').encode())
    return counts


def aggregate(records, expected=None):
    totals, people = ({group: Counter() for group in GROUPS} for _ in range(2))
    exposed = sampled = 0
    for archive, stocks in records:
        sampled += 1
        raw = None if expected is None else bytearray()
        counts = person(archive, stocks, raw)
        if raw is not None:
            expected.append(bytes(raw))
        exposed += bool(counts['physical']['choices'])
        for group, values in counts.items():
            totals[group].update(values)
            people[group].update({k: int(v > 0) for k, v in values.items()})
    for arm in ARMS:
        contexts = totals[arm]['contexts']
        for label in ('private', 'energy'):
            q = totals[arm+'_'+label]
            check(q['corners'] == 4*contexts, 'crossing denominator')
            check(label != 'energy' or not q['matched_bin_changed'], 'bin control')
    return dict(sampled=sampled, exposed=exposed, totals=totals, people=people)


def census(work):
    selected, traces, source = historical(work)
    result = aggregate(recordings(work, selected, traces))
    check(result['exposed'] == source['origins']['exposed'] and
          result['totals']['physical']['choices'] == source['native_decisions'], 'decision coverage')
    result['origins'] = source['origins']
    result['predictions'] = {kind: result['people']['opposite_'+kind]['changed_contexts'] > 0
                             for kind in ('private', 'energy')}
    return result


def pilot(native=False, workers=2):
    items, expected = replay.pilot(), []
    summary = aggregate(items, expected)
    if native:
        metadata = replay.observe(items, expected, workers)
    else:
        metadata = json.loads((HERE/'results.json').read_bytes())['pilot']['native']
        check(metadata['crossed_sha256'] == replay.digest(b''.join(expected)) and
              metadata['observer_sha256'] == replay.digest((HERE/'observe.hpp').read_bytes())
              and len(set(metadata['sources'].values())) == 2, 'pilot corner digest')
    return dict(summary, native=metadata)


def sources():
    return {name: replay.digest(path.read_bytes()) for name, path in (
        ('plan', HERE/'PLAN.md'), ('living', living.DATA/'results.json'),
        ('ecology', e.HERE/'data/summary.json'), ('stock', e.HERE/'stock/summary.json'))}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--native', action='store_true', help='replay the four fixtures in both builds')
    cli.add_argument('--work', type=Path, help='larger private living recordings in both builds')
    cli.add_argument('--workers', type=int, default=2)
    args = cli.parse_args()
    prior = json.loads((HERE/'results.json').read_bytes())
    check(sources() == prior['sources'], 'evidence drift')
    check(pilot(args.native, args.workers) == prior['pilot'], 'pilot discrepancy')
    if args.work:
        check(census(args.work) == prior['larger'], 'larger census discrepancy')
        print('Both living recordings and the full scalar census verified.')
    else:
        historical()
        print('Public receipts and pilot scores verified.')
