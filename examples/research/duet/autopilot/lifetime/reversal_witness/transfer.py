"""Matched schedule transfer for the frozen engineered six-row controller."""
import argparse
import csv
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile

from . import witness
from ..reversal import controls, native, paired, protocol as q, repeat
from ..reversal.census import BUILDS, check, digest, emit, save

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
START, COUNT = 58100001, 100
CONDITIONS = ('level', 'order', 'threshold', 'cold')


def snapshot(cold):
    cap, _ = witness.construct()
    alleles = list(map(int, cap['first_strand'].split()))
    check(len(alleles) == 90 and {i: x for i, x in enumerate(alleles) if x} ==
          {0: 1, 7: 1, 9: -1, 10: -1, 19: 1, 29: -3, 33: 1, 36: -1, 43: 1,
           49: 1, 59: 3, 61: -1, 63: 1, 65: 1, 67: 1, 70: 1, 77: -1, 79: 1,
           81: -1, 83: -1, 85: 1}, 'frozen design')
    check(cap['factual_hidden'] == '41 -41 0 -82 -82 41' and cap['gain'] == '96'
          and cap['second_strand'].split() == ['0']*90
          and cap['native_scores'] == '0 -32 -32 -32 -32 192 -32', 'preparation')
    return dict(cap, factual_hidden='0 0 0 0 0 0', actual='5') if cold else cap


def schedule(seed, mode):
    check(mode in CONDITIONS, 'unknown panel')
    plan = q.schedule(seed, 'order' if mode == 'order' else 'level')
    if mode in ('threshold', 'cold'):
        plan = replace(plan, gather=(0, 1) if 0 in plan.gather else (2, 3))
    return plan


def assess(plan, cap):
    other = paired.mirror(plan)
    left, x, y = native.assess(plan, cap)
    right, xx, yy = native.assess(other, cap)
    check(left['screen'] == right['screen'], 'orientation')
    r, s = controls.shortcuts(plan), controls.shortcuts(other)
    shortcuts = {k: paired.totals(r, s, k) for k in controls.SHORTCUTS}
    a, b = left['branches'], right['branches']
    score = paired.comparison(a, b, shortcuts)
    score['screen'] = left['screen']
    post = paired.totals(a, b, 'informative')
    gaps = [p['both_correct'] for p in left['probes']]
    row = dict(seed=plan.seed, map=''.join(map(str, plan.gather)), gap1=plan.gaps[0], gap2=plan.gaps[1],
               post1=post[0], post2=post[1], joint1=gaps[0], joint2=gaps[1],
               net=int(score['net']), screen=int(score['screen']),
               paired=int(score['passes'] and score['screen']))
    for name in ('shortcut', 'scrambled', 'noise'):
        for i, val in enumerate(score['deltas'][name]):
            row[f'{name}{i+1}'] = val
    return row, x+xx, y+yy


def panel(rows):
    scores = [dict(screen=bool(r['screen']), passes=bool(r['paired']), net=bool(r['net']),
                   deltas={k: [r[k+'1'], r[k+'2']] for k in ('shortcut', 'scrambled', 'noise')})
              for r in rows]
    return repeat.assess(scores)


def build(root, mode):
    source = native.HERE/'actor.cpp'
    exe = native.p.stress.driver.old.opening.build(root, mode, source, customize=native.p.stress.customize)
    stamp = native.stamp(exe, mode, source, ('native.py', 'protocol.py', 'controls.py',
                                            'census.py', 'PLAN.md'))
    check(stamp == (native.HERE/'data'/f'actor-{mode}.sources').read_bytes(), 'actor source drift')
    return exe


def replay(root):
    programs = [build(root, m) for m in BUILDS]
    records, checks = [], []
    for mode in CONDITIONS:
        cap = snapshot(mode == 'cold')
        for i in range(COUNT):
            start = START + repeat.SIZE*i
            inputs, expected = bytearray(), bytearray()
            for seed in range(start, start+repeat.SIZE):
                row, x, y = assess(schedule(seed, mode), cap)
                records.append(dict(mode=mode, **row))
                inputs.extend(x)
                expected.extend(y)
            for program in programs:
                check(subprocess.check_output([program], input=inputs) == expected, 'native result drift')
            checks.append(dict(mode=mode, start=start, updates=expected.count(b'\n'),
                               inputs=digest(inputs), outputs=digest(expected)))
            if (i+1) % 10 == 0:
                print(mode, i+1, 'panels matched', flush=True)
    return records, checks


def table(rows):
    body = StringIO(newline='')
    w = csv.DictWriter(body, fieldnames=rows[0], lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return body.getvalue().encode()


def capture(folder):
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as work:
        records, checks = replay(Path(work))
    save(folder/'schedules.csv', table(records))
    save(folder/'native.csv', table(checks))


def decode(blob):
    for row in csv.DictReader(StringIO(blob.decode())):
        yield {k: (v if k in ('mode', 'map', 'inputs', 'outputs') else int(v)) for k, v in row.items()}


def totals(group):
    return dict(pairs=len(group),
                first_hits=sum(r['post1'] for r in group), second_hits=sum(r['post2'] for r in group),
                joint1=sum(r['joint1'] >= 3 for r in group), joint2=sum(r['joint2'] >= 3 for r in group),
                joint_both=sum(min(r['joint1'], r['joint2']) >= 3 for r in group),
                positive=sum(r['net'] for r in group), screen=sum(r['screen'] for r in group),
                paired=sum(r['paired'] for r in group))


def summarize(records, checks):
    result = {}
    check(len(records) == COUNT*repeat.SIZE*len(CONDITIONS) and
          len(checks) == COUNT*len(CONDITIONS), 'missing rows')
    check([c['mode'] for c in checks] == [m for m in CONDITIONS for _ in range(COUNT)] and
          [r['mode'] for r in records] == [m for m in CONDITIONS for _ in range(COUNT*repeat.SIZE)],
          'condition order')
    panels = []
    for mode in CONDITIONS:
        group = [r for r in records if r['mode'] == mode]
        for j, checkrow in enumerate(c for c in checks if c['mode'] == mode):
            start = START+j*repeat.SIZE
            batch = group[j*repeat.SIZE:(j+1)*repeat.SIZE]
            expected = 0
            for seed, row in enumerate(batch, start):
                plan = schedule(seed, mode)
                check((row['seed'], row['map'], row['gap1'], row['gap2']) ==
                      (seed, ''.join(map(str, plan.gather)), *plan.gaps), 'assignment drift')
                expected += 2*(8*(192+sum(plan.gaps))+64)
                check(all(0 <= row['joint'+i] <= 4 and 0 <= row['post'+i] <= 32
                          for i in ('1', '2')), 'window limits')
                check(all(row[k] in (0, 1) for k in ('screen', 'paired', 'net')), 'status')
                check(not row['screen'] or (min(row['joint1'], row['joint2']) >= 3 and
                                            min(row['post1'], row['post2']) >= 24), 'screen')
                should_pass = row['screen'] and row['net'] and min(
                    row[k+i] for k in ('shortcut', 'scrambled', 'noise') for i in ('1', '2')) >= 4
                check(row['paired'] == should_pass, 'paired decision')
            check(checkrow['start'] == start and checkrow['updates'] == expected and
                  all(len(bytes.fromhex(checkrow[k])) == 32 for k in ('inputs', 'outputs')), 'trace stamp')
            outcome = panel(batch)
            panels.append(dict(mode=mode, start=start, screen_and_net=outcome['screen_count'],
                               first=int(outcome['first']), passed=int(outcome['passed']),
                               **{k+str(i+1): v for k, vals in outcome['margins'].items()
                                  for i, v in enumerate(vals)}))
        rows = [p for p in panels if p['mode'] == mode]
        result[mode] = dict(**totals(group), complete=len(rows), first=sum(r['first'] for r in rows),
                            passed=sum(r['passed'] for r in rows),
                            max_screen_and_net=max(r['screen_and_net'] for r in rows))
        if mode in ('threshold', 'cold'):
            result[mode]['parity'] = {a+'-'+b: totals([
                r for r in group if (r['gap1'] % 2, r['gap2'] % 2) == (i, j)])
                for i, a in enumerate(('even', 'odd')) for j, b in enumerate(('even', 'odd'))}
    return result, panels


def verify(folder=DATA, record=False, full=False):
    if full:
        with tempfile.TemporaryDirectory() as work:
            records, checks = replay(Path(work))
    else:
        records, checks = [list(decode((folder/name).read_bytes()))
                           for name in ('schedules.csv', 'native.csv')]
    results, panels = summarize(records, checks)
    tables = {'schedules.csv': table(records), 'native.csv': table(checks), 'panels.csv': table(panels)}
    summary = dict(protocol='duet.witness.transfer.v1', results=results,
                   updates=sum(c['updates'] for c in checks), actors=list(BUILDS),
                   evidence={k: digest(v) for k, v in tables.items()})
    tables['transfer.json'] = (json.dumps(summary, indent=2, sort_keys=True)+'\n').encode()
    for name, body in tables.items():
        if record:
            save(folder/name, body)
        check((folder/name).read_bytes() == body, f'{name} drift')
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=DATA)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument('--replay', action='store_true')
    modes.add_argument('--record', action='store_true')
    args = cli.parse_args()
    if args.record:
        args.folder.mkdir(exist_ok=True, parents=True)
    r = verify(args.folder, args.record, args.replay or args.record)
    print(r['updates'], 'native updates per build,', sum(x['complete'] for x in r['results'].values()),
          'matched panels')
