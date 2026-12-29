"""Reproduce the panels with absolute retry dates and a short exogenous cost record."""
from collections import Counter

from . import native as n

check, e = n.check, n.e


def condition(steps):
    return {i: (d['fee'], d['health'], d['remaining']) for i, d in enumerate(steps, 1)}


def extract(samples, original):
    """Health and upkeep must be identical across all arms on common exposure."""
    fixed = {}
    for _, _, paths in samples:
        for steps, _ in paths.values():
            for i, values in condition(steps).items():
                check(fixed.setdefault(i, values) == values, 'endogenous cost or health')
    terminal = [t for t, (_, _, after) in fixed.items() if after <= 0]
    check(not terminal or terminal == [len(fixed)], 'costs after health death')
    for row in original['steps']:
        d = e.unpack(row, original['person']['width'])
        i = d['tick']-e.ENTRY+1
        if i in fixed:
            check(fixed[i] == (d['fee'], d['health'], d['remaining']), 'historical cost or health')
    return dict(observed=len(fixed), health_end=terminal[0] if terminal else 0,
                bills=sorted(t for t, (fee, _, _) in fixed.items() if fee))


def verify_environment(data, original):
    horizon, health, bills = data['observed'], data['health_end'], data['bills']
    person = original['person']
    check(0 <= horizon <= n.HORIZON and bool(horizon) == bool(person)
          and health in (0, horizon) and sorted(set(bills)) == bills and
          all(1 <= i <= horizon for i in bills), 'exposure record')
    if not person:
        return
    for row in original['steps']:
        d = e.unpack(row, person['width'])
        i = d['tick']-e.ENTRY+1
        if i <= horizon:
            check(d['action'] in (0, 5) and d['fee'] == (i in bills)
                  and (d['remaining'] <= 0) == (health == i), 'prior receipts disagree on shared clock')


def play(person, costs, series, arm, tables):
    """Independent absolute-time implementation. Stop before any post-death update."""
    if person is None:
        return [], []
    table = tables.get(arm, tables['full'])
    bit, due, balance = 0, table['initial']+1, person['energy']
    steps, events = [], []
    for t, good in enumerate(series, 1):
        check(t <= costs['observed'], 'unobserved environment')
        take = t == due
        fee = int(t in costs['bills'])
        intake = person['uptake']*(1 if good else -1) if take else 0
        after = balance-fee-take+intake
        healthy = costs['health_end'] != t
        alive = after > 0 and healthy and person['age']+t <= person['lifespan']
        prior, pending = bit, due-t
        changed, written, gain = 0, -1, -1
        if alive and take:
            gain = int(good)
            written, delay = table['cells'][2*prior+gain]
            if arm == 'retry3':
                written, delay = 0, (0 if gain else 3)
            bit = 0 if arm == 'reset' else written
            due = t+1+delay
            changed = int(arm in ('reset', 'sham'))
        events.append((prior, pending, gain, written, changed, bit, due-t-1 if alive else pending))
        steps.append(dict(before=balance, good=int(good), fee=fee, intake=intake, action=5*take,
                          after=after, alive=int(alive)))
        balance = after
        if not alive:
            break
    return steps, events


def match(full, reset):
    steps, rows = full
    other = reset[0]
    gains = [i for i, r in enumerate(rows, 1) if r[2] == 1]
    losses = [i for i, r in enumerate(rows, 1) if r[2] == 0]
    split = gains[0] if gains else len(steps)+1
    early, late = [t for t in losses if t < split], [t for t in losses if t > split]
    before, after = next(((a, b) for b in late for a in early if
                          steps[a-1]['fee'] == steps[b-1]['fee']), (0, 0))
    loss = late[0] if late else 0
    return dict(first_gain=gains[0] if gains else 0, loss=loss,
                diverged=int(bool(loss) and min(len(steps), len(other)) >= loss+7),
                both_retried=int(bool(loss) and len(steps) >= loss+7 and len(other) >= loss+17),
                before=before, after=after, wait16=len(early), wait6=len(late))


def measure(record, quality, costs, person):
    steps, events = record
    live = len(steps)
    death = bool(steps) and not steps[-1]['alive']
    row = Counter(copies=1, live=live, entry_loss=int(not live), deaths=int(death),
                  health_deaths=int(death and costs['health_end'] == live),
                  energy_deaths=int(death and steps[-1]['after'] <= 0),
                  age_deaths=int(death and person['age']+live > person['lifespan']),
                  survived=int(live == n.HORIZON and not death),
                  scheduled_good=sum(quality), unreached_good=sum(quality[live:]),
                  missed_live=sum(d['good'] and not d['action'] for d in steps),
                  gains=sum(d['intake'] > 0 for d in steps), bad=sum(d['intake'] < 0 for d in steps),
                  activity=sum(d['action'] != 0 for d in steps), upkeep=sum(d['fee'] for d in steps),
                  gained=sum(max(0, d['intake']) for d in steps), lost=sum(max(0, -d['intake']) for d in steps),
                  net=steps[-1]['after']-steps[0]['before'] if live else 0,
                  interventions=sum(r[4] for r in events), cleared=sum(r[3] == 1 and not r[5] for r in events))
    check(row['activity'] == row['gains']+row['bad'] and
          row['gains']+row['missed_live']+row['unreached_good'] == row['scheduled_good']
          and row['net'] == row['gained']-row['lost']-row['upkeep']-row['activity']
          and row['survived']+row['entry_loss']+row['deaths'] == 1, 'accounting')
    return row
