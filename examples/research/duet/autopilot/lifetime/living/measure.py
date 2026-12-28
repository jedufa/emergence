"""Audit each physical trace before reducing it to paired exposure and cost counters."""
from ..ecology import readout, supply
from .native import STOCKS, check, e


def parse(lines, archive):
    """Expand one multi-stock section into the existing ecology scalar audit format."""
    uid = int(archive['capture']['agent'])
    record = dict(seed=archive['seed'], uid=uid, frame=archive['frame_sha256'],
                  prior=archive['prior_sha256'], person=None, fixtures=[], paths=[], steps=[])
    if lines == [f'lost {uid}']:
        return record
    tag, *values = lines[0].split()
    check(tag == 'entry', 'missing entry')
    fields = list(map(int, values))
    n = len(e.PERSON)
    person = record['person'] = dict(zip(e.PERSON, fields[:n], strict=True))
    person.update(bridge=fields[n:n+4], hidden=fields[n+4:-112], policy=fields[-112:])
    index = {}
    fixtures, paths, steps = record['fixtures'], record['paths'], record['steps']
    for line in lines[1:]:
        tag, *values = line.split()
        row = tuple(map(int, values))
        if tag == 'fixture':
            check(not paths and row == (len(fixtures),), 'fixture order')
            fixtures.append([])
        elif tag == 'branch':
            sign, arm = row
            check(0 <= arm < len(e.ARMS), 'branch index')
            paths.append(dict(sign=sign, arm=e.ARMS[arm], route=[]))
        elif tag == 'step' and not paths:
            check(fixtures and not fixtures[-1], 'fixture step')
            fixtures[-1] = list(row)
        elif tag == 'step':
            if row not in index:
                index[row] = len(steps)
                steps.append(list(row))
            paths[-1]['route'].append(index[row])
        else:
            raise ValueError('unknown trace record')
    return record


def branch(stock, subject, key, trace, switched, abundant):
    seed, uid = subject['seed'], subject['uid']
    polarity, arm = key
    m = e.measure(seed, uid, polarity, arm, trace)
    row = dict(seed=seed, uid=uid, stock=stock, polarity=polarity, arm=arm)
    for k in ('ticks', 'deaths', 'energy_deaths', 'health_deaths', 'earned', 'lost', 'upkeep',
              'activity', 'movement', 'net', 'nonzero_at_switch', 'cue_flips'):
        row[k] = m[k]
    row.update(rest=m['action0'], gather=m['action5'], attack=m['action6'],
               moves=sum(m[f'action{k}'] for k in range(1, 5)))
    # Distinguish a changed action while both copies are alive from changed mortality.
    row['arm_split'] = next((t for t, (a, b) in enumerate(zip(trace, switched))
                             if a['action'] != b['action']), '')
    split = supply.first_split(abundant, trace)
    for k in ('split_tick', 'reference_action', 'stock_action'):
        row[k] = split[k]
    t = row['split_tick']
    if t != '':
        check(readout.replace_inputs(abundant[t], trace[t], subject['person']['policy'], [3, 15]) ==
              trace[t]['scores'], 'stock inputs cannot explain first split')
    for i, t in enumerate((0, m['first_switch'], m['second_switch'])):
        window = trace[t:t+16]
        row[f'live{i}'] = m[f'exposed{i}']
        row[f'correct{i}'] = m[f'correct{i}']
        row[f'rest{i}'] = sum(d['action'] == 0 for d in window)
        row[f'gather{i}'] = sum(d['action'] == 5 for d in window)
        # A fatal harvest transfers energy but supplies no next hidden update.
        row[f'positive{i}'] = sum(d['alive'] and d['intake'] > 0 for d in window)
        row[f'negative{i}'] = sum(d['alive'] and d['intake'] < 0 for d in window)
    return row


def probe(archive, sections):
    check(tuple(sections) == STOCKS, 'stock coverage')
    baseline = None
    for stock, lines in sections.items():
        record = parse(lines, archive)
        traces = e.audit(record, archive)
        if stock != 'abundant':
            check(all(row[e.FIELDS.index('stock')] == int(stock)
                      for row in record['fixtures']+record['steps']), 'missed stock target')
        if baseline is None:
            person, baseline = record['person'], traces
        check(record['person'] == person, 'entry drift')
        for key, trace in traces.items():
            row = branch(stock, record, key, trace, traces[key[0], 'switch'], baseline[key])
            yield person, row, trace
