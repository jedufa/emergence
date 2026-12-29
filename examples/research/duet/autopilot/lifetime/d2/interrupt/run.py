"""Verify paired retention and energy outcomes in the two registered pause assays."""
import argparse
from collections import Counter
import json
from pathlib import Path

from ..physical import run as binary
from . import native as n, audit

check, e, HERE = n.check, n.e, n.HERE
COMPARATORS = ('additive', 'one_step', 'scrambled')


def hit(step):
    return step['action'] == (5 if step['good'] else 0)


def measure(steps, bits, gap):
    check(len(steps) == len(bits), 'missing state')
    horizon = 3*(16+gap)
    death = bool(steps) and not steps[-1]['alive']
    first = steps[0]['before'] if steps else 0
    final = steps[-1]['after'] if steps else 0
    net = final-first
    row = Counter(copies=1, entry_loss=int(not steps), live=len(steps), deaths=int(death),
                  energy_deaths=int(death and final <= 0),
                  health_deaths=int(death and steps[-1]['remaining'] <= 0),
                  complete=int(len(steps) == horizon), survived=int(len(steps) == horizon and not death),
                  upkeep=sum(d['fee'] for d in steps), activity=sum(d['action'] != 0 for d in steps),
                  gained=sum(max(0, d['intake']) for d in steps),
                  lost=sum(max(0, -d['intake']) for d in steps), net=net, charged=net-len(steps),
                  interventions=sum(v[3] for v in bits),
                  cleared=sum(v[3] and v[2] == 1 and v[4] == 0 for v in bits))
    check(row['gained']-row['lost']-row['upkeep']-row['activity'] == net, 'net energy')
    for k in range(3):
        start = k*(16+gap)
        stop = start+8
        resume = stop+gap
        left, pause, right = steps[start:stop], steps[stop:resume], steps[resume:resume+8]
        check(all(d['cue'] for d in left+right) and all(not d['cue'] for d in pause), 'wrong window')
        row['pause_ticks'] += len(pause)
        row['pause_deaths'] += sum(not d['alive'] for d in pause)
        row['pause_fee'] += sum(d['fee'] for d in pause)
        row['pause_changes'] += sum(v[2] >= 0 and v[0] != v[2] for v in bits[stop:resume])
        row['incoming_one'] += bool(right) and bits[stop][0] == 1
        row['carried_one'] += bool(right) and bits[stop][0] == bits[resume][0] == 1
        row[f'first{k}'] = sum(map(hit, left))
        row[f'last{k}'] = sum(map(hit, right))
        row[f'correct{k}'] = row[f'first{k}']+row[f'last{k}']
        row[f'exposed{k}'] = len(left)+len(right)
        row[f'complete{k}'] = int(len(left)+len(right) == 16)
        row[f'reached{k}'] = int(bool(right))
        row[f'post{k}'] = int(bool(right) and hit(right[0]))
        row['post_reached'] += bool(right)
        row['post_missed'] += not right
        row['post_correct'] += row[f'post{k}']
        row['post_wrong'] += bool(right) and not hit(right[0])
    return row


def matched(left, right, phase):
    counts = Counter()
    for p, q in zip(left, right, strict=True):
        a, b = p[f'reached{phase}'], q[f'reached{phase}']
        counts['both'] += a and b
        counts['full_only'] += a and not b
        counts['reset_only'] += b and not a
        counts['neither'] += not (a or b)
        counts['better'] += a and b and p[f'post{phase}'] > q[f'post{phase}']
        counts['worse'] += a and b and p[f'post{phase}'] < q[f'post{phase}']
    return counts


def tests(arms):
    full = arms['full']
    return dict(first_after=full['post_correct'] > arms['reset']['post_correct'],
                net=all(full['net'] > arms[key]['net'] for key in COMPARATORS),
                ten_points={key: all(10*(full[k]-arms[key][k]) >= 128
                                     for k in ('correct1', 'correct2')) for key in COMPARATORS},
                final_eight=all(2*full[k] > 64 for k in ('last1', 'last2')))


def summarize(rows):
    totals = {arm: {k: sum(row[k] for row in group) for k in group[0]}
              for arm, group in rows.items()}
    full = rows['full']
    gaps = {}
    for arm in n.ARMS[1:]:
        pair = binary.paired(full, rows[arm])
        diff = [p['post_correct']-q['post_correct'] for p, q in zip(full, rows[arm], strict=True)]
        pair['delta']['post_correct'] = sum(diff)
        pair['by_copy']['post_correct'] = binary.directions(diff)
        pair['by_body']['post_correct'] = binary.directions([sum(diff[i:i+2]) for i in range(0, 8, 2)])
        gaps[arm] = pair
    paired = [matched(full, rows['reset'], k) for k in range(3)]
    return dict(arms=totals, paired=gaps, post_reset=paired, tests=tests(totals))


def evaluate(work):
    meta, inputs = n.read(work)
    original = [json.loads(line) for line in (n.base.ref.HERE/'data/8.jsonl').read_bytes().splitlines()]
    reports = {gap: {arm: [] for arm in n.ARMS} for gap in n.GAPS}
    for (archive, raw), reference in zip(inputs, original, strict=True):
        for (gap, _, arm), (steps, bits) in audit.inspect(archive, raw, reference).items():
            reports[gap][arm].append(measure(steps, bits, gap))
    return dict(native=meta, selection=n.selection(),
                gaps={str(size): summarize(group) for size, group in reports.items()})


def verify(result):
    check(result['selection'] == n.selection(), 'selected tables')
    archives, _ = n.base.anchors()
    meta = result['native']
    check(meta == n.receipt(archives, meta['sources'], meta['transcript_sha256']), 'evidence drift')
    check(result['gaps'].keys() == set(map(str, n.GAPS)), 'duration coverage')
    for gap, group in result['gaps'].items():
        arms, gaps = group['arms'], group['paired']
        check(set(arms) == set(n.ARMS) and set(gaps) == set(n.ARMS[1:]), 'arm coverage')
        for arm, row in arms.items():
            check(row['copies'] == row['deaths']+row['survived']+row['entry_loss'] == 8 and
                  row['survived'] <= row['complete'] <= 8, 'survival coverage')
            check(row['net'] == row['gained']-row['lost']-row['upkeep']-row['activity']
                  and row['charged'] == row['net']-row['live'], 'aggregate ledger')
            check(row['post_correct']+row['post_wrong'] == row['post_reached'] == 24-row['post_missed']
                  and row['post_correct'] == sum(row[f'post{k}'] for k in range(3)), 'pause coverage')
            check(row['pause_ticks'] <= int(gap)*24 and row['live'] ==
                  row['pause_ticks']+sum(row[f'exposed{k}'] for k in range(3)), 'clock')
            check(row['interventions'] == (row['post_reached'] if arm in ('reset', 'sham') else 0)
                  and (arm == 'reset' or not row['cleared']), 'intervention coverage')
            for k in range(3):
                check(row[f'first{k}']+row[f'last{k}'] == row[f'correct{k}'] <= row[f'exposed{k}'] <= 128
                      and row[f'post{k}'] <= row[f'reached{k}'] <= 8, 'scheduled exposures')
        full = arms['full']
        for arm, pair in gaps.items():
            check(all(pair['delta'][k] == full[k]-arms[arm][k]
                      for k in (*binary.METRICS, 'post_correct'))
                  and pair['delta']['full_charge_only'] == full['charged']-arms[arm]['net'],
                  'paired differences')
        for phase in group['post_reset']:
            check(sum(phase[k] for k in ('both', 'full_only', 'reset_only', 'neither')) == 8
                  and phase['better']+phase['worse'] <= phase['both'], 'post-pause pairing')
        check(group['tests'] == tests(arms), 'prediction drift')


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
