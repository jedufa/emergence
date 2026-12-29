"""Reproduce the isolated, hand-designed three-row W32 witness.

One historical fixture, slots 0..63, 128 ticks or death. Panel 0 reuses
calibration fields. Panel 1 changes only the field stream. Period 0 fixes
quality, period 64 changes quality and productivity once. Both include
slower recovery and hidden quality at risk 384/1024 throughout. Same
native individual bill as challenge, no mutation or reproduction.

Each copy line records panel, period, slot, field and policy. Each step
records tick, site, destination, observed stock, initial energy and health,
fee, three private values before scoring, seven actual scores, action,
signed harvest, travel (including action), final energy, health and alive.
End records ticks, alive, gatherings, earned, lost, paid, altered scores.

These are isolated designed controls. New fields on the same origin
cannot demonstrate evolution, learning, generalization to new rules or
superiority over the full space of reactive policies.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
from hashlib import sha256
from pathlib import Path
import subprocess
import time

from .build import build, REPO

POLICIES = 'intact replayed latest stock energy_stock gather rest naive'.split()
COLS = ('panel period slot field policy ticks alive gathers earned lost paid altered '
        'moves travel feedback negative north_after_loss north_after_move damage '
        'energy living_energy first_change').split()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def scores(policy, stock, energy, state):
    """Independent scalar readout, including native first-maximum tie break."""
    s = [0]*7
    if policy in ('rest', 'gather'):
        s[0 if policy == 'rest' else 5] = 32
        return s
    s[1], s[2], s[5] = -192, 32, 64+5*(stock//4-16)
    _, d, a = state
    if policy == 'energy_stock':
        s[0] = 8*(energy//8)
    elif policy == 'naive':
        s[1] -= 576*sign(d)
    elif policy != 'stock':
        if policy == 'latest':
            d = a = state[0]
        s[1] -= 384*sign(d)+192*sign(a)
    return s


def sign(x):
    return int(x > 0)-int(x < 0)


def audit(raw, panel, period):
    stream = iter(raw.decode('ascii').splitlines())
    records = []
    for slot in range(64):
        key = (0x6da70000 if panel else 0xd4ca1000)+257*slot
        copies, fees = {}, {}
        for policy in POLICIES:
            require(next(stream) == f'copy {panel} {period} {slot} {key} {policy}', 'assignment')
            site, energy, state = 256 if slot == 34 else slot, 30, (0, 0, 0)
            rows = copies[policy] = []
            health = last = prior_move = 0
            moves = travel = feedback = negative = loss_turn = move_turn = 0
            gathers = earned = lost = paid = altered = 0
            alive = 1
            for line in stream:
                if line.startswith('end '):
                    break
                r = list(map(int, line.split()))
                t, start, dest, stock, e, h, fee = r[:7]
                act, intake, cost, after, hp, live = r[17:]
                if not rows:
                    initial = health = h
                require(alive and t == len(rows) and t < 128 and
                        (start, e, h) == (site, energy, health), 'discontinuity')
                require(fee in (0, 1) and fees.setdefault(t, fee) == fee, 'different bill')
                require(tuple(r[7:10]) == state, 'private update')
                s = scores(policy, stock, e, state)
                require(r[10:17] == s and act == s.index(max(s)), 'scores or winner')
                altered += policy == 'latest' and s != scores('intact', stock, e, state)
                moving = act in (1, 2)
                target = (site-32) % 1024 if act == 1 else site//32*32+(site+1)%32
                require(dest == (target if moving else site) and
                        (2 <= cost <= 6 if moving else cost == 0), 'travel')
                require((abs(intake) <= min(7, stock) if act == 5 else not intake)
                        and after == e-fee+intake-cost-(act == 5) and hp <= h and
                        live == int(min(after, hp) > 0), 'physical ledger')
                gathers += act == 5
                earned += max(0, intake)
                lost += max(0, -intake)
                paid += fee
                moves += moving
                travel += cost
                feedback += act == 5 and live
                negative += intake < 0 and live
                loss_turn += act == 1 and last < 0
                move_turn += act == 1 and prior_move
                site, energy, health, alive = dest, after, hp, live
                last, prior_move = intake, moving
                state = (after, after-state[0], after-state[0]-state[1])
                rows.append(r)
            end = [len(rows), alive, gathers, earned, lost, paid, altered]
            require(list(map(int, line.split()[1:])) == end and
                    (not alive or len(rows) == 128), 'terminal counters')
            first = -1
            if policy == 'replayed':
                require(rows == copies['intact'], 'no-op intervention')
            if policy == 'latest':
                for a, b in zip(copies['intact'], rows):
                    require(a[:2]+a[3:10] == b[:2]+b[3:10], 'unmatched history intervention')
                    if a[17] != b[17]:
                        first = a[0]
                        require(a[17] == 1 and a[8] < 0 and a[9] <= 0, 'first change')
                        break
                require(first >= 0 or len(rows) == len(copies['intact']), 'unexplained length')
            if policy == 'stock':
                require(all(a[:10]+a[17:] == b[:10]+b[17:]
                            for a, b in zip(rows, copies['latest'], strict=True)), 'stock control')
            records.append([panel, period, slot, key, policy, *end, moves, travel, feedback,
                            negative, loss_turn, move_turn, initial-health, energy, alive*energy, first])
    require(next(stream, None) is None, 'unexpected copy')
    return records


def run(work, panel):
    require(not work.is_relative_to(REPO), 'external directory required')
    work.mkdir(parents=True)
    for mode in ('main', 'alt'):
        exe = build(work, mode, 'witness.cpp')
        start = time.monotonic()
        periods = (0, 64)
        with ThreadPoolExecutor(2) as pool:
            tapes = list(pool.map(lambda p: subprocess.check_output(
                [exe, str(panel), str(p)], timeout=240), periods))
        print(mode, round(time.monotonic()-start, 3), 'seconds',
              sha256((work/f'{mode}.sources').read_bytes()).hexdigest(), flush=True)
        results = []
        for period, raw in zip(periods, tapes, strict=True):
            path = work/f'tape{period}.gz'
            if mode == 'main':
                path.write_bytes(gzip.compress(raw, mtime=0))
            else:
                require(raw == gzip.decompress(path.read_bytes()), 'CPU build disagreement')
            results.extend(audit(raw, panel, period))
            print(panel, period, sha256(raw).hexdigest(), flush=True)
    with (work/'rows.csv').open('x') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(COLS)
        writer.writerows(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--panel', type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    run(args.work.resolve(), args.panel)
