"""One private reading at a time, stopping at the first changed winner."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .native import RECOVERY, UID, check, decisions, digest, r, read, window

HERE = Path(__file__).resolve().parent
MODES = ('stale', 'plus', 'minus')
THRESHOLDS = (6, 64, 295)


def propose(trace, mode):
    """Yields zero-based edit positions, including unmodified stale controls."""
    check(mode in MODES, 'unknown edit')
    for i in range(int(mode == 'stale'), len(trace)-1):
        value = trace[i].energy
        replacement = trace[i-1].energy if mode == 'stale' else value + (1 if mode == 'plus' else -1)
        # Native balances are signed 16-bit integers. Never clamp a one-unit edit.
        if 1 <= replacement <= 32767:
            yield i, replacement


def detail(hit):
    if hit is None:
        return None
    return dict(edit=hit['edit'], choice=hit['choice'], gap=hit['gap'],
                actual=hit['before'], alternative=hit['after'],
                actual_tie=hit['margin'] == 0, alternative_tie=hit['altered_margin'] == 0)


def count(hits):
    strict = [h for h in hits if decisions.strict(h)]
    return dict(changed=len(hits), strict=len(strict),
                decisions=len({h['choice'] for h in hits}),
                strict_decisions=len({h['choice'] for h in strict}))


def longest(hits):
    if not hits:
        return None
    maximum = max(h['gap'] for h in hits)
    ties = [h for h in hits if h['gap'] == maximum]
    return dict(gap=maximum, count=len(ties), decisions=len({h['choice'] for h in ties}),
                first=detail(ties[0]))


def summarize(n, mode, attempts):
    status = Counter(tag for _, tag, _ in attempts)
    hits = [h for _, _, h in attempts if h is not None]
    edits = [i for i, tag, _ in attempts if tag != 'unchanged']
    check(all(h['before'] != h['after'] and h['gap'] == h['choice']-h['edit']-1 >= 0
              and h['choice'] <= n for h in hits), 'intervening update count')
    check(len(edits) == status['merged']+status['end']+len(hits)
          and status['changed'] == len(hits), 'outcome accounting')
    exposure = {}
    for g in THRESHOLDS:
        qualifying = [h for h in hits if h['gap'] >= g]
        # Edit index i corresponds to reading i+1. Earliest choice is i+2+g.
        exposure[str(g)] = dict(eligible=sum(i+2+g <= n for i in edits), **count(qualifying))
    def transitions(events):
        return dict(Counter(f"{h['before']}_to_{h['after']}" for h in events))

    strict = [h for h in hits if decisions.strict(h)]
    return dict(attempted=len(attempts), out_of_range=max(0, n-1-int(mode=='stale'))-len(attempts),
                unchanged=status['unchanged'], edits=len(edits), merged=status['merged'],
                end=status['end'], actual_ties=sum(h['margin']==0 for h in hits),
                alternative_ties=sum(h['altered_margin']==0 for h in hits),
                transitions=transitions(hits), strict_transitions=transitions(strict),
                longest=longest(hits), longest_strict=longest(strict),
                thresholds=exposure, **count(hits))


def member(uid, pair, trace):
    rows, model = r.decode(pair), r.source.model(pair)
    n = len(trace)
    check(n >= 2 and not trace[-1].energy and all(0 < t.energy <= 32767 for t in trace[:-1]),
          'balance clock')
    for i, step in enumerate(trace[:-1]):
        check(decisions.first_change(rows, model, trace, i, step.energy, n) == ('merged', None),
              'sham did not reproduce factual state')
    summary, pooled = {}, []
    ninth = dict(status='short', through_305=False, first=None)
    for mode in MODES:
        attempts = []
        for i, value in propose(trace, mode):
            if value == trace[i].energy:
                tag, hit = 'unchanged', None
            else:
                tag, hit = decisions.first_change(rows, model, trace, i, value, n)
            attempts.append((i, tag, hit))
            if hit is not None:
                pooled.append(hit)
            if mode == 'stale' and i == 8:
                reaches = n >= 305 and (hit is None or hit['choice'] >= 305)
                ninth = dict(status=tag, through_305=reaches, first=detail(hit))
        summary[mode] = summarize(n, mode, attempts)
    return dict(uid=uid, choices=n, updates=n-1, tied_choices=sum(
        decisions.best(step.scores)[1] == 0 for step in trace), ninth=ninth, tests=summary,
                across_tests=count(pooled))


def verify(work, observations):
    group, lives, meta = read(work, observations)
    members = [member(u, group.pairs[u], lives[u]) for u in group.subjects]
    focal, = [m for m in members if m['uid'] == UID]
    check(focal['ninth']['through_305'] and focal['ninth']['first'] ==
          dict(edit=9, choice=305, gap=295, actual=0, alternative=5,
               actual_tie=False, alternative_tie=False), 'positive control')
    other = [m for m in members if m['uid'] != UID and m['choices'] >= 305]
    check(len(other) == 2, 'exposure group')
    timed = sum(bool(m['ninth']['first'] and m['ninth']['first']['choice'] == 305) for m in other)
    delayed = sum(m['tests']['stale']['thresholds']['64']['strict'] > 0 for m in other)
    return dict(protocol='duet.access.own.v1', native=meta, recovery_sha256=RECOVERY,
                plan_sha256=digest((window.HERE/'EXPRESS.md').read_bytes()),
                decisions=sum(m['choices'] for m in members), members=members,
                other_long_carriers=len(other), repeated_timing=timed, stale_strict_64=delayed,
                predictions=dict(neither_repeats=timed == 0, at_least_one_strict_64=delayed > 0))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True, help='existing private witness directory')
    cli.add_argument('--observations', type=Path, required=True, help='private six-carrier recording')
    cli.add_argument('--record', type=Path, help='write aggregate to a fresh path')
    args = cli.parse_args()
    result = verify(args.work, args.observations)
    payload = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(payload)
    else:
        check(payload == (HERE/'results.json').read_bytes(), 'own-history results drift')
    print(result['decisions'], 'historical choices checked.', digest(payload))
