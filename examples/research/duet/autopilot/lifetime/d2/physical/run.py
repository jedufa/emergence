"""Verify the registered schedules, private recordings and paired energy comparisons."""
import argparse
import json
from pathlib import Path

from . import native as n, audit

check, e, HERE = n.check, n.e, n.HERE
METRICS = ('net', 'charged', 'live', 'deaths', 'complete', 'survived',
           'correct0', 'correct1', 'correct2', 'last0', 'last1', 'last2')


def measure(steps, family):
    a, b = n.FAMILIES[family]
    death = bool(steps) and not steps[-1]['alive']
    first = steps[0]['before'] if steps else 0
    final = steps[-1]['after'] if steps else 0
    net = final-first
    row = dict(copies=1, entry_loss=int(not steps), live=len(steps), deaths=int(death),
               energy_deaths=int(death and final <= 0),
               health_deaths=int(death and steps[-1]['remaining'] <= 0),
               complete=int(len(steps) == 64), survived=int(len(steps) == 64 and not death),
               upkeep=sum(d['fee'] for d in steps), activity=sum(d['action'] != 0 for d in steps),
               gained=sum(max(0, d['intake']) for d in steps),
               lost=sum(max(0, -d['intake']) for d in steps), net=net, charged=net-len(steps))
    check(row['gained']-row['lost']-row['upkeep']-row['activity'] == net, 'net energy')
    for k, start in enumerate((0, a, a+b)):
        window = steps[start:start+16]
        hits = [d['action'] == (5 if d['good'] else 0) for d in window]
        row[f'exposed{k}'] = len(hits)
        row[f'complete{k}'] = int(len(hits) == 16)
        row[f'correct{k}'] = sum(hits)
        row[f'last{k}'] = sum(hits[8:])
        row[f'both{k}'] = int(len(hits) == 16 and {d['action'] for d in window} == {0, 5})
    return row


def directions(deltas):
    return [sum(x > 0 for x in deltas), deltas.count(0), sum(x < 0 for x in deltas)]


def paired(full, other):
    check(len(full) == len(other) == 8, 'missing pairs')
    diffs = {k: [f[k]-o[k] for f, o in zip(full, other, strict=True)] for k in METRICS}
    delta = {k: sum(values) for k, values in diffs.items()}
    # Additional accounting check. Charge only the supplied full rule.
    delta['full_charge_only'] = sum(row['charged'] for row in full)-sum(row['net'] for row in other)
    wins, bodies = {}, {}
    for k in ('net', 'correct1', 'correct2'):
        values = diffs[k]
        wins[k] = directions(values)
        bodies[k] = directions([sum(values[i:i+2]) for i in range(0, 8, 2)])
    return dict(delta=delta, by_copy=wins, by_body=bodies)


def summarize(rows):
    totals = {arm: {k: sum(row[k] for row in group) for k in group[0]}
              for arm, group in rows.items()}
    gaps = {arm: paired(rows['full'], rows[arm]) for arm in n.ARMS[1:]}
    return dict(arms=totals, paired=gaps, **tests(gaps, totals['full']))


def tests(gaps, full):
    gaps = [gaps[control]['delta'] for control in ('additive', 'scrambled')]
    return dict(prediction=all(d[k] > 0 for k in ('net', 'correct1', 'correct2') for d in gaps),
                ten_points=all(10*d[k] >= 128 for k in ('correct1', 'correct2') for d in gaps),
                final_eight=all(2*full[k] > 64 for k in ('last1', 'last2')))


def evaluate(work):
    meta, inputs = n.read(work)
    original = [json.loads(line) for line in (n.ref.HERE/'data/8.jsonl').read_bytes().splitlines()]
    reports = {family: {arm: [] for arm in n.ARMS} for family in n.FAMILIES}
    for (archive, raw), reference in zip(inputs, original, strict=True):
        for (family, _, arm), steps in audit.inspect(archive, raw, reference).items():
            reports[family][arm].append(measure(steps, family))
    return dict(native=meta, selection=n.selection(),
                families={name: summarize(group) for name, group in reports.items()})


def verify(result):
    check(result['selection'] == n.selection(), 'selected tables')
    archives, _ = n.anchors()
    meta = result['native']
    check(meta['plan_sha256'] == n.PLAN and meta['reference_sha256'] == n.REFERENCE
          and meta['selection_sha256'] == n.PIN and meta['transcript_sha256']
          and meta['readout_sha256'] == e.digest((HERE/'readout.cpp').read_bytes())
          and meta['schedules_sha256'] == e.digest(b''.join(map(n.message, archives)))
          and set(meta['sources']) == {'main', 'alt'} and len(set(meta['sources'].values())) == 2,
          'physical evidence mismatch')
    check(result['families'].keys() == n.FAMILIES.keys(), 'family coverage')
    for group in result['families'].values():
        arms, gaps = group['arms'], group['paired']
        check(set(arms) == set(n.ARMS) and set(gaps) == set(n.ARMS[1:]), 'arm coverage')
        for row in arms.values():
            check(row['copies'] == row['deaths']+row['survived']+row['entry_loss'] == 8 and
                  row['survived'] <= row['complete'] <= 8 and row['live'] <= 512,
                  'survival clocks')
            check(row['net'] == row['gained']-row['lost']-row['upkeep']-row['activity']
                  and row['charged'] == row['net']-row['live'], 'aggregate ledger')
            for k in range(3):
                check(0 <= row[f'last{k}'] <= 64 and
                      row[f'last{k}'] <= row[f'correct{k}'] <= row[f'exposed{k}'] <= 128 and
                      0 <= row[f'both{k}'] <= row[f'complete{k}'] <= 8, 'fixed windows')
        full = arms['full']
        for arm, pair in gaps.items():
            check(all(pair['delta'][k] == full[k]-arms[arm][k] for k in METRICS)
                  and pair['delta']['full_charge_only'] == full['charged']-arms[arm]['net'],
                  'paired differences')
            for unit, total in (('by_body', 4), ('by_copy', 8)):
                for signs in pair[unit].values():
                    check(len(signs) == 3 and min(signs) >= 0 and sum(signs) == total, 'pair counts')
        check(all(group[k] == value for k, value in tests(gaps, full).items()), 'prediction drift')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, help='private two-build recordings')
    args = cli.parse_args()
    results = json.loads((HERE/'results.json').read_bytes())
    verify(results)
    if args.work:
        check(results == evaluate(args.work), 'physical reconstruction drift')
        print('Both native recordings and scalar audit agree.')
    else:
        print('Public receipts and paired totals verified.')
