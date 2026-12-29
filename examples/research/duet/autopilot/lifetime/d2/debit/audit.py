"""Compare charged decisions with both scalar reconstruction and a no-fee prefix."""
from collections import Counter

from ..interrupt import run as old, native as previous
from . import native as n

e, check = n.e, n.check
FIXED = ('tick', 'uid', 'age', 'site', 'destination', 'cue', 'good', 'stock', 'action',
         'move', 'intake', 'health', 'remaining', 'terrain', 'scores')


def cumulative(count, period, offset):
    """Number of levies in [0, count). Includes a fee at the initial choice if offset=0."""
    return 0 if not period or count <= offset else 1+(count-1-offset)//period


def energy_bin(value):
    check(-1 <= value <= 32767, 'pre-choice balance outside signed bounds')
    # C++ truncates -1 / 8 toward zero.
    return e.clip(max(0, value)//8-16)


def prefix(steps, period, offset):
    for i, d in enumerate(steps, 1):
        if d['after']-cumulative(i, period, offset) <= 0 or not d['alive']:
            return i
    return len(steps)


def line(lines, label):
    tag, *words = next(lines).split()
    check(tag == label, 'unexpected record')
    return tuple(map(int, words))


def path(lines, reference, arm, interval, table, person, genes):
    period, offset = interval
    uncharged, states = reference
    count = prefix(uncharged, period, offset)
    if not uncharged:
        return [], []
    energy, hidden, state = person['energy'], person['hidden'], 0
    check(energy+6*len(uncharged) <= 32767, 'energy headroom')
    steps, events = [], []
    for t, original in enumerate(uncharged[:count]):
        d = e.unpack(list(line(lines, 'step')), person['width'])
        native, extra = line(lines, 'fee')
        bit = line(lines, 'bit')
        check(native == original['fee'] and extra == int(t % period == offset)
              and d['fee'] == native+extra, 'fee amount or timing')
        check(all(d[k] == original[k] for k in FIXED), 'uncharged path mismatch')
        check(d['before'] == energy == original['before']-cumulative(t, period, offset)
              and energy > 0 and d['hidden'] == hidden, 'state discontinuity')
        before_act = energy-d['fee']
        features = original['features'].copy()
        features[1] = energy_bin(before_act)
        check(d['features'] == features, 'debited energy bin or other feature')
        policy = old.audit.policy(table['A'], state)
        # Reconstruct the native correction, even though these action tables
        # are silent on feature 1. The native buffer test uses nonzero weights.
        correction = energy_bin(energy)-features[1]
        scores = [sum(w*x for w, x in zip(policy[k:k+16], features, strict=True))
                  +correction*policy[k+1] for k in range(0, 112, 16)]
        check(scores == d['scores'] and scores.index(max(scores)) == d['action'] ==
              old.audit.action(table['A'], state, d['cue']), 'policy or actuator')
        intake = person['uptake']*(1 if d['good'] else -1) if d['action'] == 5 else 0
        after = before_act-int(d['action'] != 0)+intake
        check(-9 <= after <= 32767 and intake == d['intake'] and
              d['after'] == after == original['after']-cumulative(t+1, period, offset),
              'physical balance or prefix prediction')
        alive = after > 0 and d['remaining'] > 0 and d['age']+1 <= person['lifespan']
        updated = e.next_hidden(genes, hidden, after) if alive else hidden
        check(d['alive'] == alive and d['updated'] == updated, 'private update or death')
        check(bit == old.audit.event(state, d, arm, False, table['T'])
              and bit[0] == states[t][0] and (not alive or bit == states[t]), 'feedback or bit')
        check((after > energy) == (intake > 0), 'changed gain sign')
        state, energy, hidden = bit[-1], after, updated
        steps.append(d)
        events.append(bit)
    check(len(steps) == count and (not steps[-1]['alive'] or count == len(uncharged)),
          'unexpected stopping time')
    return steps, events


def measure(record, baseline, gap, interval):
    steps, events = record
    original = baseline[0]
    period, offset = interval
    data = old.measure(steps, events, gap)
    row = Counter({k: data[k] for k in (
        'copies', 'entry_loss', 'live', 'deaths', 'energy_deaths', 'health_deaths', 'survived',
        'pause_ticks', 'pause_deaths', 'activity', 'gained', 'lost', 'net', 'correct0', 'correct1',
        'correct2', 'post_correct', 'post_reached')})
    row['truncated'] = int(len(steps) < len(original))
    if steps:
        row['min_prepaid'] = min(d['before']-d['fee'] for d in steps)
        row['min_settled'] = min(d['after'] for d in steps)
    for t, d in enumerate(steps):
        base = original[t]
        extra = d['fee']-base['fee']
        due = d['before']-d['fee']
        row['ordinary'] += base['fee']
        row['extra'] += extra
        row['extra_blank'] += extra and not d['cue']
        row['both'] += d['fee'] == 2
        row['bin_edges'] += energy_bin(d['before']) != energy_bin(due)
        row['prepaid_nonpositive'] += due <= 0
        row['rescued'] += due <= 0 and d['alive']
        row['prepaid_negative'] += due < 0
        row['hidden_changed'] += d['hidden'] != base['hidden']
        row['earlier_death'] += base['alive'] and not d['alive']
    check(row['ordinary']+row['extra'] == data['upkeep'] and
          row['extra'] == cumulative(row['live'], period, offset), 'bill reconciliation')
    return row


def inspect(archive, raw, original, charged):
    baseline = old.audit.inspect(archive, raw, original)
    person = original['person']
    strands, width, _, _, _, _ = e.late.p.decode(archive['capture'])
    offsets = e.late.p.OFFSETS
    genes = [sum(side[i] for side in strands if i < len(side)) for i in range(offsets[width])]
    for start in offsets[:width]:
        genes[start+2:start+9] = [0]*7
    lines = iter(charged.decode('ascii').splitlines())
    tables = previous.selection()
    for gap in previous.GAPS:
        for period, offset in n.RATES:
            if period and person:
                check(next(lines) == f'price {gap} {period} {offset}', 'fee grid')
            for sign in (-1, 1):
                result = {}
                for arm in n.ARMS:
                    prior = baseline[gap, sign, arm]
                    record = prior
                    if period and person:
                        check(next(lines) == f'branch {sign} {previous.ARMS.index(arm)}', 'branch drift')
                        record = path(lines, prior, arm, (period, offset), tables[arm], person, genes)
                    result[arm] = measure(record, prior, gap, (period, offset))
                yield gap, period, offset, sign, result
    check(next(lines, None) is None, 'trailing observations')
