"""Reconcile the fee grid and compute robust discrete break-even rates."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path

from ..interrupt import native as previous
from . import native as n, audit

e, check, HERE = n.e, n.check, n.HERE
FILES = ('totals.csv', 'pairs.csv', 'thresholds.csv')
PRICE_ORDER = (1, 4, 8, 16, 0)


def encode(rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def decode(raw):
    return [{k: int(v) if k != 'arm' else v for k, v in row.items()}
            for row in csv.DictReader(io.StringIO(raw.decode('ascii')))]


def directed():
    """Compare nested fee calendars. The slower one removes scheduled charges."""
    for fast, slow in zip(PRICE_ORDER, PRICE_ORDER[1:]):
        for offset in range(slow or fast):
            yield (fast, offset % fast), (slow, offset if slow else 0)


def summarize(table):
    """Use every offset and every slower tested calendar, including free operation."""
    values = {k: [table[k, off] for off in range(k or 1)] for k in PRICE_ORDER}
    safe = None
    for k in reversed(PRICE_ORDER):
        if min(values[k]) <= 0:
            break
        safe = k
    row = dict(rate='none' if safe is None else safe,
               decreases=sum(table[slow] < table[fast] for fast, slow in directed()))
    for period, group in values.items():
        row[f'min{period}'] = min(group)
        row[f'max{period}'] = max(group)
        row[f'ties{period}'] = group.count(0)
        row[f'losses{period}'] = sum(x < 0 for x in group)
    return row


def thresholds(pairs):
    summaries = []
    for gap in previous.GAPS:
        rows = [r for r in pairs if r['gap'] == gap]
        for body in range(5):
            for sign in ((-1, 1, 0) if body else (0,)):
                subset = [r for r in rows if (not body or r['body'] == body)
                          and (not sign or r['sign'] == sign)]
                for comparison in ('equal', 'full_only'):
                    values = defaultdict(int)
                    for row in subset:
                        values[row['period'], row['offset']] += row[comparison]
                    check(values.keys() == set(n.RATES), 'incomplete fee profile')
                    summaries.append(dict(gap=gap, body=body, sign=sign, comparison=comparison,
                                          **summarize(values)))
    return summaries


def grid(inputs):
    references = (previous.base.ref.HERE/'data/8.jsonl').read_bytes().splitlines()
    totals, pairs = defaultdict(Counter), []
    for body, (((archive, raw), charged), original) in enumerate(zip(inputs, references, strict=True), 1):
        base = {}
        for gap, period, offset, sign, group in audit.inspect(archive, raw, json.loads(original), charged):
            for arm, scores in group.items():
                total = totals[gap, period, offset, arm]
                for field in ('min_prepaid', 'min_settled'):
                    if field in scores:
                        value = scores.pop(field)
                        total[field] = min(total.get(field, value), value)
                total.update(scores)
            full, other = (group[k] for k in n.ARMS)
            if not period:
                base[gap, sign] = other['net']
            pairs.append(dict(gap=gap, period=period, offset=offset, body=body, sign=sign,
                              full=full['net'], one=other['net'], equal=full['net']-other['net'],
                              full_only=full['net']-base[gap, sign],
                              full_live=full['live'], one_live=other['live'],
                              full_survived=full['survived'], one_survived=other['survived']))
    grouped = [dict(gap=g, period=p, offset=o, arm=a, **row)
               for (g, p, o, a), row in totals.items()]
    return grouped, sorted(pairs, key=lambda row: tuple(row[k] for k in
                         ('gap', 'period', 'offset', 'body', 'sign')))


def validate(totals, pairs):
    source = n.prior()['gaps']
    ordered = [(gap, p, off) for gap in previous.GAPS for p, off in n.RATES]
    check([(r['gap'], r['period'], r['offset'], r['arm']) for r in totals]
          == [(*k, arm) for k in ordered for arm in n.ARMS], 'aggregate grid')
    check([(r['gap'], r['period'], r['offset'], r['body'], r['sign']) for r in pairs]
          == [(*k, body, sign) for k in ordered for body in range(1, 5) for sign in (-1, 1)],
          'paired grid')
    cells, series = defaultdict(list), defaultdict(dict)
    for row in pairs:
        g, p, off, i, s = (row[k] for k in ('gap', 'period', 'offset', 'body', 'sign'))
        cells[g, p, off].append(row)
        path = series[g, i, s]
        path[p, off] = row
        check(row['equal'] == row['full']-row['one'] and
              row['full_only'] == row['full']-path[0, 0]['one'], 'comparison margins')
    for path in series.values():
        for fast, slow in directed():
            check(all(path[slow][k] >= path[fast][k] for k in
                      ('full_live', 'one_live', 'full_survived', 'one_survived')), 'mortality ordering')
    for r in totals:
        g, p, off, arm = (r[k] for k in ('gap', 'period', 'offset', 'arm'))
        group = cells[g, p, off]
        name = 'full' if arm == 'full' else 'one'
        if not p:
            anchor = source[str(g)]['arms'][arm]
            check(all(r[k] == anchor[k] for k in anchor if k in r)
                  and r['ordinary'] == anchor['upkeep'], 'uncharged results')
        check(r['net'] == r['gained']-r['lost']-r['activity']-r['ordinary']-r['extra'] and
              r['extra'] == sum(audit.cumulative(q[name+'_live'], p, off) for q in group),
              'aggregate charges')
        check(r['net'] == sum(q[name] for q in group) and
              r['live'] == sum(q[name+'_live'] for q in group) and
              r['survived'] == sum(q[name+'_survived'] for q in group), 'paired totals')
        check(r['survived']+r['deaths']+r['entry_loss'] == r['copies'] == 8
              and 0 <= r['post_correct'] <= r['post_reached'] <= 24
              and all(0 <= r[f'correct{k}'] <= 128 for k in range(3)), 'survival or opportunities')


def artifacts(meta, totals, pairs):
    validate(totals, pairs)
    profiles = thresholds(pairs)
    forecast = {}
    for gap in previous.GAPS:
        equal, full = [row for row in profiles if row['gap'] == gap and row['body'] == 0]
        forecast[str(gap)] = dict(equal=equal['rate'] == 1, full_only_slow=min(full['min8'], full['min16']) > 0,
                                  full_only_fast=full['max1'] <= 0)
    outputs = dict(zip(FILES, map(encode, (totals, pairs, profiles)), strict=True))
    summary = dict(native=meta, predictions=forecast, sha256={k:e.digest(v) for k, v in outputs.items()})
    outputs['results.json'] = (json.dumps(summary, indent=2, sort_keys=True)+'\n').encode()
    return outputs


def evaluate(control, work):
    meta, inputs = n.read(control, work)
    return artifacts(meta, *grid(inputs))


def verify(control=None, work=None):
    if work is not None:
        outputs = evaluate(control, work)
    else:
        meta = json.loads((HERE/'results.json').read_bytes())['native']
        check(meta == n.receipt(meta['sources'], meta['transcript_sha256']),
              'receipt fields')
        outputs = artifacts(meta, *(decode((HERE/key).read_bytes()) for key in FILES[:2]))
    for name, body in outputs.items():
        check((HERE/name).read_bytes() == body, 'debit evidence drift '+name)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--control', type=Path, help='uncharged interruption traces')
    cli.add_argument('--work', type=Path, help='charged observations')
    args = cli.parse_args()
    check((args.control is None) == (args.work is None), 'supply both directories or neither')
    verify(args.control, args.work)
    print('All paired fee schedules verified.')
