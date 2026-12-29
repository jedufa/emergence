"""Cross-check every native offer against a compact balance-only replay."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from . import fixture as f

check, digest = f.check, f.e.digest
INDICES = range(100, 200)
DEVELOPMENT = range(4)
ROLES = [(s, m) for s in f.POLARITIES for m in f.MODES]


def physical(plan, initial, mode, body, tape):
    """Second reconstruction, via balance differences rather than strand replay."""
    a, b, offers = plan
    energy, health, history = 128, 96, []
    lag = {'one': 1, 'two': 2}.get(mode, 5)
    for t, (cue, noise) in enumerate(offers):
        if mode == 'reset' and t in (a, a+b):
            history.clear()
        if mode == 'rest':
            bias = -32
        elif mode == 'gather' or not history:
            bias = 32
        else:
            old = history[-lag-1] if len(history) > lag else 0
            bias = 32 + 96*f.e.sign(history[-1]-old)
        score = bias + 160*cue
        gather = int(score > 0)
        middle = initial if mode == 'unchanged' or t < a or t >= a+b else -initial
        truth = bool(cue > 0 or cue == 0 and middle == 1)
        good = noise == 1 if mode == 'irrelevant' and cue == 0 else truth
        fee, damage = tape[t]
        check(fee in (0, 1) and damage >= 0, 'bad bill or damage')
        intake = gather*body['uptake']*(1 if good else -1)
        after = energy + intake - gather - fee
        remaining = health-damage
        alive = int(after > 0 and remaining > 0 and t+1 <= body['lifespan'])
        yield dict(tick=t, cue=cue, action=5*gather, bias=bias, correct=int(gather == truth),
                   good=int(good), fee=fee, intake=intake, before=energy, after=after,
                   health=health, remaining=remaining, alive=alive, score=score)
        if not alive:
            break
        check(after <= 1023, 'difference formula depends on unclipped readings')
        history.append(after)
        energy, health = after, remaining


def native_check(raw, stock, i, body, tape):
    subject, traces = f.audit(raw, stock, i)
    check(subject == body, 'subject changed')
    for key, path in traces.items():
        replay = physical(f.schedule(i), *key, body, tape)
        for actual, expected in zip(path, replay, strict=True):
            check(actual['scores'][5] == expected['score'] and all(
                actual[k] == v for k, v in expected.items() if k not in ('bias', 'correct', 'score')),
                'difference replay drift')
    return sum(map(len, traces.values()))


def capture(indices):
    """Retain compact replay data. Every full transcript gets a content hash."""
    stamps, hashes, body, tape = {}, {}, None, None
    for mode in f.census.BUILDS:
        with tempfile.TemporaryDirectory() as work:
            exe, files = f.build(Path(work), mode)
            stamps[mode] = digest(files)
            for i in indices:
                for stock in f.STOCKS:
                    raw = f.observe(exe, stock, i)
                    if body is None:
                        body, traces = f.audit(raw, stock, i)
                        longest = max(traces.values(), key=len)
                        tape = [[d['fee'], d['health']-d['remaining']] for d in longest]
                    if len(tape) < len(f.schedule(i)[2]):
                        _, traces = f.audit(raw, stock, i)
                        longest = max(traces.values(), key=len)
                        check(len(longest) == len(f.schedule(i)[2]), 'incomplete physical tape')
                        tape.extend([[d['fee'], d['health']-d['remaining']] for d in longest[len(tape):]])
                    n = native_check(raw, stock, i, body, tape)
                    key = f'{stock}/{i}'
                    row = dict(decisions=n, sha256=digest(raw))
                    check(hashes.setdefault(key, row) == row, 'build disagreement')
                if i % 20 == 0:
                    print(mode, i, 'audited', flush=True)
    check(len(set(stamps.values())) == 2, 'missing source difference')
    return dict(body=body, tape=tape, native=hashes, sources=stamps)


def windows(plan):
    a, b, offers = plan
    return [[t for t in range(start, end) if offers[t][0] == 0][:16]
            for start, end in ((a, a+b), (a+b, len(offers)))]


def observation(path, slots):
    live = [path[t] for t in slots if t < len(path)]
    feedback = [k+1 for k, d in enumerate(live) if d['intake'] and d['alive']]
    return Counter(assigned=16, live=len(live), missing=16-len(live), absent=int(not live),
                   correct=sum(d['correct'] for d in live),
                   tail=sum(d['correct'] for d in live[8:]),
                   gather=sum(int(d['action'] == 5) for d in live),
                   good=sum(int(d['intake'] > 0 and d['alive']) for d in live),
                   bad=sum(int(d['intake'] < 0 and d['alive']) for d in live),
                   **{'first_'+str(feedback[0] if feedback else 'absent'): 1})


def matched(x, y, slots):
    """Replay both private signs at identical physical inputs and all three cues.

    All coefficients other than scent and constant are zero. The same
    six other scores compete on every fork and rest wins a zero tie.
    """
    pairs = Counter(scheduled=16, live=0, both=0, reversed=0, same=0)
    for t in slots:
        if t >= min(len(x), len(y)):
            continue
        a, b = x[t], y[t]
        for d in (a, b):
            check(d['cue'] == 0 and d['bias'] == d['score'] and -160 < d['bias'] <= 160,
                  'anchor failure')
            check(d['action'] == 5*int(d['bias'] > 0), 'middle choice')
            # Removing the private output leaves 32 on every middle offer.
            check(d['bias'] in (-64, 32, 128), 'private contribution')
        check(a['good'] != b['good'], 'non-opposite histories')
        pairs['live'] += 1
        pairs['both' if a['correct'] and b['correct'] else
              'reversed' if a['action'] != b['action'] else 'same'] += 1
    return pairs


def first_split(x, y):
    different = next((t for t, (a, b) in enumerate(zip(x, y))
                      if a['action'] != b['action']), None)
    intake = next((t for t, (a, b) in enumerate(zip(x, y))
                   if a['intake'] != b['intake']), None)
    check(different is None or intake is not None and different > intake, 'early divergence')
    return intake, different


def report(receipts, indices):
    info, totals = {}, {m: Counter() for m in f.MODES}
    counts = {m: [Counter(), Counter()] for m in f.MODES}
    pairs = [Counter(), Counter()]
    seen, witness = set(), None
    body, tape = receipts['body'], receipts['tape']
    check(len(tape) == max(len(f.schedule(i)[2]) for i in indices), 'physical tape length')
    for i in indices:
        plan = f.schedule(i)
        slots = windows(plan)
        traces = {k: list(physical(plan, *k, body, tape)) for k in ROLES}
        for stock in f.STOCKS:
            key = f'{stock}/{i}'
            seen.add(key)
            check(sum(map(len, traces.values())) == receipts['native'][key]['decisions'],
                  'native coverage')
        for (s, mode), path in traces.items():
            anchors = [d for d in path if d['cue']]
            totals[mode].update(copies=1, scheduled=len(plan[2]), live=len(path),
                                deaths=1-path[-1]['alive'], final_health=path[-1]['remaining'],
                                energy=path[-1]['after']-128, fees=sum(d['fee'] for d in path),
                                anchors=len(anchors), correct_anchors=sum(d['correct'] for d in anchors))
            for j, slot in enumerate(slots):
                counts[mode][j].update(observation(path, slot))
        x, y = traces[1, 'five'], traces[-1, 'five']
        for j, slot in enumerate(slots):
            pairs[j].update(matched(x, y, slot))
        info[str(i)] = {}
        for s in f.POLARITIES:
            path = traces[s, 'five']
            check(path == traces[s, 'sham'], 'replay sham')
            first, split = first_split(path, traces[s, 'unchanged'])
            check(first is None or first >= plan[0], 'premature changed harvest')
            info[str(i)][str(s)] = dict(first_different_intake=first, first_different_action=split,
                                         correct=[observation(path, u)['correct'] for u in slots])
            if split is not None and witness is None:
                witness = dict(schedule=i, initial=s, switch=plan[0],
                               changed=path[max(0, first-5):split+1],
                               steady=traces[s, 'unchanged'][max(0, first-5):split+1])
    check(seen == set(receipts['native']), 'schedule coverage')
    check(all(v['anchors'] == v['correct_anchors'] for v in totals.values()), 'anchor errors')
    controls = ('gather', 'rest', 'one', 'two', 'irrelevant')
    margin = [{m: trial['correct']-counts[m][j]['correct'] for m in controls}
              for j, trial in enumerate(counts['five'])]
    target = totals['five']['energy'] > 0 and all(
        10*min(margin[j].values()) >= trial['assigned'] and 4*trial['tail'] > trial['assigned']
        for j, trial in enumerate(counts['five']))
    return dict(protocol='duet.threshold.live.v1', schedules=len(indices), uid=1, new_origins=0,
                receipt_sha256=digest(payload(receipts)),
                per_stock=totals, windows=counts, paired=pairs,
                margins=margin, stronger_target=target, outcomes=info, witness=witness)


def payload(info):
    return (json.dumps(info, sort_keys=True, separators=(',', ':'))+'\n').encode()


def verify(folder=f.HERE, *, replay=False, record=False, development=False):
    indices = DEVELOPMENT if development else INDICES
    label = 'development' if development else 'evaluation'
    log = folder/(label+'.json')
    receipt = capture(indices) if replay or record else json.loads(log.read_bytes())
    summary = report(receipt, indices)
    for name, value in ((log, receipt), (folder/(label+'_results.json'), summary)):
        if record:
            f.e.late.save(name, payload(value))
        check(name.read_bytes() == payload(value), 'receipt drift')
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=f.HERE)
    cli.add_argument('--development', action='store_true')
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument('--record', action='store_true')
    choice.add_argument('--replay', action='store_true')
    result = verify(**vars(cli.parse_args()))
    print(result['protocol'], result['schedules'], result['margins'], result['stronger_target'])
