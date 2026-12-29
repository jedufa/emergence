"""Independent public calculation with the reference bodies' common upkeep and health."""
from collections import Counter

from . import native as n

check, e = n.check, n.e


def environment(original):
    """Use only the original records at this site. Require agreement on every shared tick."""
    known, person = {}, original['person']
    for row in original['steps']:
        d = e.unpack(row, person['width'])
        t = d['tick']-e.ENTRY
        if 0 <= t < 60:
            costs = d['fee'], d['health'], d['remaining']
            check(d['site'] == d['destination'] == person['site'] and d['action'] in (0, 5)
                  and known.setdefault(t, costs) == costs, 'unequal reference exposures')
    return known


def play(person, costs, offers, initial, arm, tables):
    if person is None:
        return []
    table, state, balance = tables.get(arm, tables['k2']), 1, person['energy']
    steps = []
    for t, (cue, flip, coin) in enumerate(offers):
        target = -initial if 20 <= t < 40 else initial
        latent = cue == target
        good = bool(coin) if arm == 'coin' else latent ^ bool(flip)
        take = state*cue > 0
        check(t in costs, 'unsupported exposure')
        fee, health, remaining = costs[t]
        intake = person['uptake']*(1 if good else -1) if take else 0
        after = balance+intake-take-fee
        alive = after > 0 and remaining > 0 and person['age']+t+1 <= person['lifespan']
        prior, feedback, written = state, -1, 0
        if alive and take:
            feedback = int(after > balance)
            check(feedback == good, 'unexpected net sign')
            written = cue*table[2*(abs(prior)-1)+feedback]
            state = (1 if written > 0 else -1) if arm == 'collapse' else written
        steps.append(dict(cue=cue, latent=latent, good=good, action=5*take, fee=fee, intake=intake,
                          health=health, remaining=remaining, before=balance, after=after, alive=alive,
                          event=(prior, feedback, written, state)))
        if not alive:
            break
        balance = after
    return steps


def score(steps, phase):
    rows = steps[20*phase:20*phase+20]
    correct = [int(bool(d['action']) == d['latent']) for d in rows]
    actual = [int(bool(d['action']) == d['good']) for d in rows]
    row = Counter(copies=1, scheduled=20, live=len(rows), latent=sum(correct),
                  first5=sum(correct[:5]), last5=sum(correct[15:]), realized=sum(actual),
                  contrary=sum(d['good'] != d['latent'] for d in rows),
                  good_gathers=sum(d['intake'] > 0 for d in rows),
                  bad_gathers=sum(d['intake'] < 0 for d in rows),
                  activity=sum(d['action'] != 0 for d in rows),
                  gain_writes=sum(d['event'][1] == 1 for d in rows),
                  updates=sum(d['event'][1] >= 0 for d in rows),
                  state_flips=sum(d['event'][0]*d['event'][-1] < 0 for d in rows),
                  strong_before=sum(abs(d['event'][0]) > 1 for d in rows),
                  upkeep=sum(d['fee'] for d in rows),
                  gained=sum(max(0, d['intake']) for d in rows),
                  lost=sum(max(0, -d['intake']) for d in rows),
                  net=sum(d['after']-d['before'] for d in rows),
                  deaths=sum(not d['alive'] for d in rows),
                  energy_deaths=sum(d['after'] <= 0 for d in rows),
                  health_deaths=sum(d['remaining'] <= 0 for d in rows),
                  entered=int(bool(rows)), survived=int(len(rows) == 20 and rows[-1]['alive']))
    check(row['activity'] == row['good_gathers']+row['bad_gathers'] and
          row['net'] == row['gained']-row['lost']-row['upkeep']-row['activity'] and
          row['entered'] == row['deaths']+row['survived'], 'phase ledger')
    return row


def split(k1, k2):
    """Classify the first choice changed by retaining magnitude, on the shared prefix."""
    for i, (a, b) in enumerate(zip(k1, k2)):
        if a['action'] != b['action']:
            check(i > 0 and all(a[k] == b[k] for k in ('before', 'health', 'cue', 'good')),
                  'unmatched physical split')
            previous = k2[i-1]
            check(abs(previous['event'][0]) == 2 and previous['intake'] < 0
                  and previous['event'][0]*previous['event'][-1] > 0, 'unexplained split')
            return 'misleading' if previous['latent'] else 'genuine'
        check(all(a[k] == b[k] for k in a if k != 'event'), 'physical split before action')
    check(len(k1) == len(k2), 'unexplained length split')
    return 'none'
