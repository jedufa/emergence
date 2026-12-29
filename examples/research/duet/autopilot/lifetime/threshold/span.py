"""Verify the score-step obstruction and test the full sensed scent span."""
import argparse
from collections import Counter
from itertools import product
import json
from math import gcd

from . import entry

check, source, native = entry.check, entry.source, entry.native
LEVELS = range(-16, 128)
SPANS = (32, 48, 64, 96, 128, 143)


def resolution(cap, policy):
    """Minimum nonzero private contrast is at least gain times a gcd."""
    strands, width, prefix, readings, _, gain = native.p.decode(cap)
    weights = [sum(s[k] for s in strands if k < len(s)) for k in range(width*(width+9))]
    on, contrast = [], []
    for i in range(width):
        k = i*(i+9)
        active = bool(weights[k] or any(weights[k+9+2*j] and on[j] for j in range(i)))
        check(active or prefix[i] == 0, 'unreachable prefix')
        on.append(active)
        contrast.append(weights[k+7]-weights[k+2] if active else 0)
    return policy[88]-policy[8], gain*gcd(*contrast), contrast, weights, prefix, readings


def screen(slope, step, span):
    # One intercept is in (−slope * middle, −slope * low], the other
    # in (−slope * high, −slope * middle]. The full span is half-open.
    if slope <= 0:
        return 'slope'
    if not step:
        return 'no_contrast'
    return 'permitted' if step < span*slope else 'step'


def history_pairs(genes, prefix, readings):
    for lag in range(2, 12):
        v = readings[-lag]
        for kind, a, b in (('wide', 16, 128), ('local', max(1, v-1), v+1)):
            states = []
            for x in (a, b):
                h = prefix
                for j, r in enumerate(readings):
                    h = entry.e.next_hidden(genes, h, x if j == 11-lag else r)
                states.append(tuple(map(native.sign, h)))
            yield kind, lag, states


def options(signals, cap, genes, record, stock):
    """Independently recover the score lines from delivered scores and strands."""
    p = record['person']
    current = record['first'][stock]
    slopes = p['policy'][8::16]
    actual = [native.sign(x) for x in p['hidden']]
    gain = int(cap['gain'])
    tables = {}
    for signals_now in signals:
        lines = []
        for action in range(7):
            change = gain*sum((x-original)*genes[i*(i+9)+2+action]
                              for i, (x, original) in enumerate(zip(signals_now, actual, strict=True)))
            lines.append(current['scores'][action] - current['features'][8]*slopes[action] + change)
        choices = []
        for cue in LEVELS:
            scores = [b+m*cue for b, m in zip(lines, slopes, strict=True)]
            choices.append(scores.index(max(scores)))
        tables[signals_now] = choices
    return tables


def sign_set(box):
    return list(product(*[range(native.sign(lo), native.sign(hi)+1) for lo, hi in box]))


def witness(choices, states, *, fixed_anchors=True):
    """Keep both anchors identical across histories, as well as the middle."""
    first = {}
    for s in states:
        for t in states:
            if s == t:
                continue
            x, y = choices[s], choices[t]
            low = 0 if fixed_anchors else next((i for i in range(len(x)) if x[i] == y[i] == 0), None)
            high = len(x)-1 if fixed_anchors else next(
                (i for i in reversed(range(len(x))) if x[i] == y[i] == 5), None)
            if low is None or high is None or not (x[low] == y[low] == 0 and x[high] == y[high] == 5):
                continue
            mid = next((i for i in range(low+1, high) if x[i] == 0 and y[i] == 5), None)
            if mid is not None:
                first = dict(levels=[LEVELS[i] for i in (low, mid, high)], rest=s, gather=t)
                break
        if first:
            break
    return first


def assess(record, cap, wide_anchors):
    person = record['person']
    m, step, contrast, genes, prefix, past = resolution(cap, person['policy'])
    status = {str(span): screen(m, step, span) for span in SPANS}
    result = dict(seed=record['seed'], uid=person['uid'], slope=m, quantum=step,
                  driven_contrast=contrast, contexts={})
    if status['143'] != 'permitted':
        return result, status
    free, fixed = entry.envelope(native.Model(cap), prefix, person['energy'])
    all_signs, bounded = sign_set(free), sign_set(fixed)
    pairs = list(history_pairs(genes, prefix, past+person['bridge']))
    check(all(set(pair) <= set(bounded) for _, _, pair in pairs), 'outside prefix box')
    for stock in entry.STOCKS:
        tables = options(all_signs, cap, genes, record, stock)
        hits = {}
        for label, states in (('free', all_signs), ('fixed', bounded)):
            candidate = witness(tables, states, fixed_anchors=wide_anchors)
            if candidate:
                hits[label] = candidate
        for label, lag, states in pairs:
            candidate = witness(tables, states, fixed_anchors=wide_anchors)
            if candidate:
                hits.setdefault(label, dict(candidate, lag=lag))
        if hits:
            result['contexts'][stock] = hits
    return result, status


def report(*, wide_anchors=True):
    source.verify()
    raw = (source.DATA/'entries.jsonl').read_bytes()
    check(entry.e.digest(raw) == entry.ENTRY_SHA, 'original entries')
    assignments = source.n.assignments()[1]
    by_span = {str(k): Counter() for k in SPANS}
    records = []
    for line, r in zip(raw.splitlines(), assignments, strict=True):
        item = json.loads(line)
        check(item['seed'] == r['seed'], 'entry order')
        if not item['person']:
            continue
        row, status = assess(item, r['capture'], wide_anchors)
        records.append(row)
        for k, condition in status.items():
            by_span[k][condition] += 1
    counts = {stock: {stage: sum(stage in r['contexts'].get(stock, {}) for r in records)
                      for stage in ('free', 'fixed', 'wide', 'local')} for stock in entry.STOCKS}
    return dict(assigned=512, exposed=len(records), fixed_anchors=wide_anchors,
                spans=by_span, hits=counts, candidates=[r for r in records if r['contexts']],
                slopes={str(k): v for k, v in Counter(r['slope'] for r in records).items()},
                above_three=[r for r in records if r['slope'] > 3],
                slope_quantum_sha256=entry.e.digest(entry.e.emit(records)))


def verify(folder=entry.HERE, *, record=False, interior=False):
    data = report(wide_anchors=not interior)
    path = folder/('interior.json' if interior else 'span.json')
    body = (json.dumps(data, sort_keys=True, indent=2)+'\n').encode()
    if record:
        entry.e.late.save(path, body)
    check(body == path.read_bytes(), 'range drift')
    return data


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', action='store_true')
    cli.add_argument('--interior', action='store_true')
    data = verify(**vars(cli.parse_args()))
    print(data['spans'], data['hits'])
