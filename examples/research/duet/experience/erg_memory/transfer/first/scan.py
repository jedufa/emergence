"""Follow the first ordinary-to-exchange gain, with a checked next proposal."""
import argparse
import json
from pathlib import Path

from .. import evidence as e
from .. import bounds as h

t, v, check = e.t, e.v, e.check
HERE = Path(__file__).resolve().parent
PAIR = ('C', 'XC')
OTHERS = ('WC', 'RC', 'B', 'XB', 'F', 'XF', 'WF', 'RF', 'LB', 'LC', 'LF')
LIMIT = 10


def proposal(size, extra=False):
    check(38 < size < 792, 'outside the search interval')
    plan = v.read(e.d.HERE/'plans/half_c.json')
    arms = []
    for key in OTHERS if extra else PAIR:
        cond = t.RULES[key]
        m, law, intervention = cond
        arms.append(dict(arm_id=t.a.label(cond), mode=m, law=law, intervention=intervention))
    budget = 360 if extra else 240
    p = dict(plan, founders=size, arms=arms, control_arm=arms[0]['arm_id'],
             question='Where is the earliest exchange rescue of ordinary copy in the first 792 positions and how long did its ordinary branch last?',
             hypothesis='Exchanged transmission sustains one otherwise failing case, despite ordinary copy reaching the challenge.',
             alternative='The early pairing counts do not replicate or another branch succeeds at that position.',
             prediction='At the first such gain, all modes entered and the ordinary copy branch ended before halfway through the challenge.',
             falsifier='No gain, a second successful condition at the chosen position, a developmental loss or ordinary copy reaching the halfway mark rejects the respective claim.',
             budget=dict(plan['budget'], max_gpu_seconds=budget, max_elapsed_seconds=budget+180))
    v.check_plan(p)
    return ('check_' if extra else 'seek_')+str(size), p


def gain(c):
    return c.pair(*(t.RULES[k] for k in PAIR))['gains']


def narrow(low, high, n, wins):
    check(low < high and n == (low+high)//2 and low < n < high, 'unexpected cut')
    check(type(wins) is int and 0 <= wins <= 2, 'impossible gain count')
    return (low, n) if wins else (n, high)


def cohort(p, r):
    c = t.a.Cohort(p['founders'])
    c.add(p, r)
    return c


def validate(old, more, tests):
    check(not tests.keys() & more.keys(), 'duplicate')
    check(set(more) == set(e.ORDER[:len(more)]), 'invalid main study prefix')
    e.joint(old, {**more, **tests}, order=(*e.ORDER[:len(more)], *tests))
    seen = set()
    for name, (plan, record) in {**old, **more, **tests}.items():
        if record['state'] != 'completed':
            continue
        arms = v.check_plan(plan)
        main = arms[plan['control_arm']]
        for other in arms.values():
            if other != main:
                edge = plan['founders'], frozenset((main, other))
                if name in tests:
                    check(edge not in seen, 'duplicate pairing')
                seen.add(edge)


def duration(arms):
    low, high = arms
    check(high.size-low.size == 1, 'nonadjacent endpoints')
    c = high.net(low)
    x, y = (t.RULES[k] for k in PAIR)
    check(gain(c) == 1 and c.alive[x] == 0 and c.alive[y] == 1 and c.entry[1] == 1,
          'not a copy rescue')


def amount(small, large):
    end = v.PREFIX + v.CHALLENGE
    ticks = large-small-end-v.PREFIX
    check(1 <= ticks <= v.CHALLENGE, 'inconsistent paired work')
    return dict(ordinary_challenge=ticks, exchange_challenge=v.CHALLENGE,
                duration_gain=v.CHALLENGE-ticks, before_half=2*ticks < v.CHALLENGE)


def analyze(old, more, data):
    validate(old, more, data)
    initial = h.pilot.pilot(old)[0]
    larger = h.blocks.collect(old, 792)[0]
    check(gain(initial) == 0 and gain(larger) == 2, 'inconsistent anchors')
    lo, hi, used = 38, 792, set()
    outcome = dict(steps=[])
    def due(n, extra=False):
        name, expected = proposal(n, extra)
        if name not in data:
            check(used == set(data), 'out-of-order evidence')
            return name, expected
        check(name not in used and data[name][0] == expected, 'repeated or different plan')
        used.add(name)
        return None
    samples = {38: initial, 792: larger}
    totals = {}
    while hi-lo > 1:
        n = (lo+hi)//2
        check(len(used) < LIMIT, 'bisection limit')
        nxt = due(n)
        if nxt:
            outcome.update(bracket=[lo, hi])
            return outcome, nxt
        p, r = data['seek_'+str(n)]
        samples[n] = c = cohort(p, r)
        totals[n] = r['performance']['logical_world_ticks']
        wins = gain(c)
        lo, hi = narrow(lo, hi, n, wins)
        outcome['steps'].append(dict(n=n, gains=wins, bracket=[lo, hi]))
    duration((samples[lo], samples[hi]))
    outcome.update(bracket=[lo, hi], zero_based_position=lo)
    if lo not in totals or hi not in totals:
        check(used == set(data), 'unnecessary checks at anchor')
        return outcome, None
    outcome.update(amount(totals[lo], totals[hi]))
    for n in (lo, hi):
        nxt = due(n, True)
        if nxt:
            return outcome, nxt
        samples[n].add(*data['check_'+str(n)])
    check(used == set(data), 'unexpected evidence')
    single = samples[hi].net(samples[lo])
    wins = [k for k, condition in t.RULES.items() if single.alive[condition]]
    check(wins == ['XC'], 'different survival signature')
    outcome.update(entered=[k for k in 'BCF' if single.entry[t.RULES[k][0]]],
                   all_entered=all(single.entry.values()), surviving=wins)
    return outcome, None


def audit(folder=None):
    old, more, _ = e.verify()
    data = v.verify(HERE) if list((HERE/'data').glob('*.json')) else {}
    if folder:
        e.check_exports.check_all(folder, {**more, **data})
    result, nxt = analyze(old, more, data)
    pending = set()
    for path in (HERE/'attempts').glob('*.json'):
        plan = v.read(HERE/'plans'/path.name)
        v.check_failed(plan, v.read(path))
        if path.stem not in data:
            check(nxt == (path.stem, plan), 'different failed proposal')
            pending.add(path.stem)
    if pending:
        result.update(unreconciled=sorted(pending))
        return result, None
    return result, nxt


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--exports', type=Path)
    cli.add_argument('--write-next', action='store_true')
    args = cli.parse_args()
    result, nxt = audit(args.exports)
    print(json.dumps(result, sort_keys=True))
    if nxt:
        name, p = nxt
        print('Next proposal', name)
        if args.write_next:
            path = HERE/'plans'/(name+'.json')
            path.parent.mkdir(exist_ok=True)
            with path.open('x') as out:
                out.write(json.dumps(p, indent=2)+'\n')
