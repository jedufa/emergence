"""Where do the one-unit changes enter and how do they reach a choice?"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from . import native as n

HERE = Path(__file__).resolve().parent
r, check = n.r, n.check
SUBJECT, TARGET = 176236, 202


def replay(trace, rows, edits, capture=False):
    """Edits use one-based update numbers. Never cross a different choice."""
    start = min(edits)
    check(start >= 1 and max(edits) < len(trace), 'update order')
    state, pairs = trace[start-1].state, []
    for i in range(start, len(trace)):
        value = trace[i-1].energy + edits.get(i, 0)
        check(0 < value <= 32767, 'invalid balance')
        state = r.update(rows, state, value)
        step = trace[i]
        if capture:
            pairs.append((step.state, state))
        if state == step.state and i >= max(edits):
            return 0, pairs
        scores, action, strict = r.score(rows, state, step.base)
        if action != step.action:
            check(not capture or i-start < 6 or (strict and step.scores.count(max(step.scores)) == 1),
                  'non-strict delayed effect')
            return i+1, pairs
    return 0, pairs


def attribution(rows, step, alt):
    original = step.state
    scores, new, strict = r.score(rows, alt, step.base)
    check(strict and new != step.action, 'no strict reversal')
    required, sufficient, delta = [], [], [0]*7
    for i in range(len(rows)):
        row = i+1
        inserted = original[:i]+alt[i:i+1]+original[i+1:]
        restored = alt[:i]+original[i:i+1]+alt[i+1:]
        changes, win, _ = r.score(rows, inserted, step.base)
        if win == new:
            sufficient.append(row)
        if r.score(rows, restored, step.base)[1] != new:
            required.append(row)
        delta = [v+x-y for v, x, y in zip(delta, changes, step.scores, strict=True)]
    check([x+y for x, y in zip(delta, step.scores, strict=True)] == scores,
          'score decomposition')
    return tuple(required), tuple(sufficient), tuple(delta), tuple(scores)


def run_length(history, index):
    longest = current = 0
    for baseline, changed in history:
        check(baseline != changed, 'unexpected merger')
        current = current+1 if baseline[index] == changed[index] else 0
        longest = max(longest, current)
    return longest


def key(values):
    return ' '.join(map(str, values))


def timing(change):
    if not change:
        return 'none'
    return 'same' if change == TARGET else ('earlier' if change < TARGET else 'later')


def compute(work, folder):
    group, lives, meta = n.read(work, folder)
    trace, pair = lives[SUBJECT], group.pairs[SUBJECT]
    rows = r.decode(pair)
    check(len(trace) == 394 and len(rows) >= 5, 'carrier history')
    step = trace[TARGET-1]
    full, times, direction, unit = {}, {}, Counter(), Counter()
    required, sufficient, scores, deltas = Counter(), Counter(), Counter(), Counter()
    states, records, carriers = set(), [], Counter()
    for i in range(1, len(trace)):
        for sign in (-1, 1):
            if not 0 < trace[i-1].energy+sign <= 32767:
                continue
            change, history = replay(trace, rows, {i: sign}, True)
            times[i, sign] = change
            if i < TARGET:
                if change and change < TARGET:
                    label = 'earlier'
                elif change == TARGET:
                    label = 'target'
                elif len(history) >= TARGET-i and history[TARGET-i-1][0] != history[TARGET-i-1][1]:
                    label = 'different_state_same_choice'
                else:
                    label = 'merged'
                unit[label] += 1
            if not change or change-i-1 < 6:
                continue
            check(change == TARGET, 'unexpected delayed choice')
            direction[str(i % 2)+'_'+str(sign)] += 1
            full[i, sign] = history
            alt = history[-1][1]
            req, suff, delta, changed = attribution(rows, step, alt)
            required[key(req)] += 1
            sufficient[key(suff)] += 1
            scores[key(changed)] += 1
            deltas[key(delta)] += 1
            states.add(alt)
            check(n.decisions.dense_scores(r.source.model(pair), alt, step.base) == changed,
                  'independent final score')
            longest = run_length(history, 4)
            for x, y in history:
                carriers[key(j+1 for j, (l, h) in enumerate(zip(x, y, strict=True)) if l != h)] += 1
            records.append(dict(index=i, edit=sign, delay=change-i-1, hidden_fifth=longest,
                                touches_limit=any(abs(v) == 1023 for p in history
                                                  for side in p for v in side)))
    check(len(full) == 58 and len(records) == 58, 'delayed edits')
    other = Counter(timing(times.get((i, -s), 0)) for i, s in full)
    double, together = Counter(), Counter()
    for i, sign in full:
        if 0 < trace[i-1].energy+2*sign <= 32767:
            double[replay(trace, rows, {i: 2*sign})[0]] += 1
        else:
            double[-1] += 1
    for (i, s), (j, z) in combinations(full, 2):
        if i != j:
            together[replay(trace, rows, {i: s, j: z})[0]] += 1
    def describe(counter):
        tally = Counter()
        for value, count in counter.items():
            tally[timing(value) if value >= 0 else 'unavailable'] += count
        return dict(total=sum(counter.values()), timing=tally,
                    first={str(v): num for v, num in sorted(counter.items())})
    return dict(subject=SUBJECT, choice=TARGET, first_positions=records, parity=direction,
                opposite=other, distinct_updates=len({i for i, s in full}), pre_202=unit,
                factual_scores=step.scores, altered_scores=scores, score_deltas=deltas,
                terminal_states=len(states), requires_row=required, sufficient_row=sufficient,
                differing_rows=carriers, doubled=describe(double), paired=describe(together),
                plan_sha256=n.digest((HERE/'MECHANISM.md').read_bytes()),
                archive_sha256=n.digest((HERE/'results.json').read_bytes()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    cli.add_argument('--observations', type=Path, required=True)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    path = HERE/'mechanism.json'
    result = compute(args.work, args.observations)
    raw = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with path.open('xb') as f:
            f.write(raw)
    check(raw == path.read_bytes(), 'altered result')
    print('Unit effects and pairs agree.')
