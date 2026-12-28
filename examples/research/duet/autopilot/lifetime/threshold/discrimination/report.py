"""One receipt per assigned order and exact aggregate comparisons."""
from collections import Counter
import csv
from io import StringIO
from itertools import groupby
from math import comb

from . import exchange, model as m, query as q, scoring as s


def table(columns, rows):
    out = StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(columns)
    writer.writerows(rows)
    return out.getvalue().encode()


def trace(path):
    if path is None:
        return ''
    text = f'{path.status}/{path.energy}/{path.hidden[1]}'
    if path.queries:
        text += '/' + ''.join(str(v['intact', 0].action) for v in path.queries.values())
        if ('silent', 0) in next(iter(path.queries.values())):
            text += '/' + ''.join(str(v['silent', 0].action) for v in path.queries.values())
    return text


def survey(ranges):
    values = sorted(ranges)
    sequence = zip(*(ranges[h][1] for h in values), strict=True)
    lo, runs = 7, []
    for actions, group in groupby(sequence):
        hi = lo + sum(1 for _ in group) - 1
        runs.append([lo, hi, *actions])
        lo = hi + 1
    return dict(values=values, representatives=[ranges[h][0] for h in values], runs=runs)


def summarize(scores, n, paths, ranges):
    report = dict(assigned=len(paths), status={}, support=survey(ranges), comparisons={})
    m.check(len(paths) == comb(n, n//2), 'assignment count')
    sides = m.SIDES if n == 12 else m.SIDES[:3]
    for side in sides:
        report['status'][side] = Counter(row[side].status for row in paths.values())
    if n == 12:
        report['status_change'] = Counter(row['N'].status+'/'+row['H'].status for row in paths.values())

    # If acquisition differs between sides, a separate pair-only table is needed.
    for row in paths.values():
        m.check(len({row[x].status for x in ('N', 'A', 'B')}) == 1, 'orientation-specific losses')
    matched = {o: p for o, p in paths.items() if p['N'].status == 'C'}
    report['matched'] = len(matched)
    report['both_in_final_phase'] = sum(len(set(o[n//2:])) == 2 for o in matched)
    report['binding'] = {}
    report['actions'] = {}
    for key in q.BASE:
        groups = dict(all=Counter(), both=Counter())
        actions = {cue: Counter() for cue in m.SCENTS}
        for order, row in matched.items():
            s.binding(scores, groups, key, order, row)
            for cue in m.SCENTS:
                test = row['N'].queries[key, cue]
                actions[cue][test['intact', 0].action] += 1
        report['binding'][key] = groups
        report['actions'][key] = actions
    for side in ('N', 'H') if n == 12 else ('N',):
        complete = {o: p[side] for o, p in paths.items() if p[side].status == 'C'}
        group = 'base' if side == 'N' else 'abundant'
        block = dict(private=Counter(p.hidden[1] for p in complete.values()))
        report['comparisons'][group] = block
        for key in q.BASE if side == 'N' else ('cross',):
            for order, path in complete.items():
                s.timing(scores, group, key, order, path)
            block[key] = s.contrasts(complete, key)
        if n >= 10:
            block['extra_status'] = Counter(p.extra.status for p in complete.values())
            extended = {o: p.extra for o, p in complete.items() if p.extra.status == 'C'}
            changes = Counter()
            for order, path in extended.items():
                s.timing(scores, group+'_extra', 'cross', order, path)
                old = complete[order].queries['cross', 0]['intact', 0]
                new = path.queries['cross', 0]['intact', 0]
                changes[s.direction(old.action, new.action)] += 1
            block['changes'] = changes
            block['extra'] = s.contrasts(extended, 'cross', True)
    return report


def analyze(tape, policy, genes, stream=None):
    design = q.design(tape, policy)
    scores = s.Scores()
    receipts, durations = [], {}
    total = ties = 0
    for n in m.LENGTHS:
        paths, ranges = {}, {}
        for order in m.orders(n):
            log = m.Transcript(stream)
            row = q.replay(tape, policy, genes, log, order, design, ranges)
            paths[order] = row
            total += log.decisions
            ties += log.ties
            high = row.get('H')
            receipts.append((n, order, *(trace(row.get(k)) for k in m.SIDES),
                             trace(row['N'].extra), trace(high.extra if high else None),
                             log.decisions, log.sha.hexdigest()))
        durations[n] = summarize(scores, n, paths, ranges)
        if n == 10:
            complete = {o: p['N'] for o, p in paths.items() if p['N'].status == 'C'}
    transfers, pairs, effects = exchange.run(tape, policy, genes, stream, design, complete)
    if stream is not None:
        m.check(next(stream, None) is None, 'extra native output')
    columns = ('n', 'order', 'neutral', 'A', 'B', 'abundant', 'extra', 'abundant_extra',
               'decisions', 'sha256')
    pair_columns = ('left', 'right', 'age', 'left_h', 'right_h', 'boundary', 'status',
                    'decisions', 'sha256')
    return (dict(decisions=total, motor_ties=ties, design=design,
                 durations=durations, exchange=transfers),
            {'orders.csv': table(columns, receipts), 'scores.csv': table(scores.columns, scores.rows()),
             'pairs.csv': table(pair_columns, pairs), 'effects.csv': table(exchange.COLUMNS, effects)})
