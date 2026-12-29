"""Run isolated physical controls on one historical W32 fixture in two CPU builds.

Arm bits 1, 2 and 4 select slower recovery, persistent hidden quality and
64-tick seasons. Risk is per 1,024. Subjects are slots 0–63 of a single
historical origin. Each keeps its native physiology and initial site.
Different field keys supply the added rules. These are matched diagnostic
copies, never 64 independent founders. No competitor, mating or mutation.

Fixed policies rest, gather, alternate 24 ticks gathering and 24 resting
(pulse), or move east every eighth or sixteenth tick. Below 40 stock the
wait and seek policies rest and move east respectively, otherwise gather.
Loss moves east after a harvest that lowered energy. Seek_loss applies
either trigger. Sham policies substitute independent quality in the loss
trigger only. These external decisions incur native physical costs but no
circuit cost and need not be expressible in a given evolved controller.

Summary columns are totals. Travel includes the action debit as well as
movement. Feedback counts gatherings survived, negative the subset with
spoiled uptake. Low stock counts decisions below 32. Recoveries count
in-place returns to at least 40 after falling below 32. Energy includes
the last balance even on death. Living energy sums balances at tick 128
with zero for earlier deaths.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import subprocess
import time

from .build import build, REPO

HEADER = ('arm risk slot field site policy ticks alive gathers moves travel earned lost '
          'energy health damage feedback negative low_stock recoveries').split()
POLICIES = ('rest gather pulse east8 east16 wait seek loss sham seek_loss seek_sham').split()
PANELS = [(arm, risk) for arm in range(8) for risk in (144, 384)]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(raw):
    """Integer totals. Every clipped history and every death contributes once."""
    rows = csv.DictReader(StringIO(raw.decode('ascii')))
    check(rows.fieldnames == HEADER, 'calibration columns')
    table, resting = {}, {}
    for arm, risk in PANELS:
        for j in range(64):
            for policy in POLICIES:
                r = next(rows)
                check(r.pop('policy') == policy, 'wrong policy')
                d = {k: int(v) for k, v in r.items()}
                site = 256 if j == 34 else j  # W32 initial placement
                check([d[k] for k in HEADER[:5]] == [arm, risk, j, 0xd4ca1000+257*j, site],
                      'changed isolation, site or field')
                t, a = d['ticks'], d['alive']
                check(0 < t <= 128 and a in (0, 1) and (not a or t == 128) and
                      a == int(min(d['health'], d['energy']) > 0), 'lifecycle')
                check(0 <= d['negative'] <= d['feedback'] <= d['gathers'] <= t-d['moves']
                      and 0 <= 2*d['moves'] <= d['travel'] <= 6*d['moves'] and
                      d['energy'] == 30+d['earned']-d['lost']-d['gathers']-d['travel'],
                      'energy ledger')
                check(0 <= d['earned']+d['lost'] <= 7*d['gathers'] and
                      min(d['damage'], d['earned'], d['lost']) >= 0 and
                      0 <= d['low_stock'] <= t and 0 <= d['recoveries'] <= t,
                      'physical bounds')
                if policy == 'rest':
                    state = t, a, d['health'], d['damage'], d['energy']
                    check(not (d['gathers'] or d['moves']) and
                          state == resting.setdefault(j, state), 'rest invariance')
                elif policy in ('gather', 'pulse', 'wait'):
                    check(d['moves'] == 0, 'stationary policy')
                    if policy != 'wait':
                        count = t if policy == 'gather' else 24*(t//48)+min(24, t % 48)
                        check(d['gathers'] == count, 'fixed gathering')
                else:
                    check(d['moves']+d['gathers'] == t, 'travel policy')
                    if policy in ('east8', 'east16'):
                        check(d['moves'] == t // int(policy[4:]), 'travel cadence')
                key = arm, risk, policy
                totals = table.setdefault(key, [0]*(len(HEADER)-6)+[0])
                for i, k in enumerate(HEADER[6:]):
                    totals[i] += d[k]
                totals[-1] += a*d['energy']
    check(next(rows, None) is None, 'duplicate rows')
    result = StringIO()
    writer = csv.writer(result, lineterminator='\n')
    writer.writerow(['arm', 'risk', 'policy', 'assigned', *HEADER[6:], 'living_energy'])
    for key, totals in table.items():
        writer.writerow([*key, 64, *totals])
    return result.getvalue().encode('ascii')


def run(work, jobs):
    check(not work.is_relative_to(REPO), 'use a fresh directory outside the repository')
    work.mkdir(parents=True)
    for mode in ('main', 'alt'):
        exe = build(work, mode, 'calibrate.cpp')
        start = time.monotonic()

        def run_one(pair):
            return subprocess.check_output([exe, *map(str, pair)], timeout=240)

        with ThreadPoolExecutor(jobs) as pool:
            body = b''.join(pool.map(run_one, PANELS))
        raw = (','.join(HEADER)+'\n').encode('ascii') + body
        (work/f'{mode}.csv').write_bytes(raw)
        table = summarize(raw)
        if mode == 'main':
            (work/'summary.csv').write_bytes(table)
        else:
            check(raw == (work/'main.csv').read_bytes(), 'calibration builds disagree')
        print(mode, round(time.monotonic()-start, 3), 'seconds', sha256(raw).hexdigest(),
              sha256((work/f'{mode}.sources').read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--jobs', type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    run(args.work.resolve(), args.jobs)
