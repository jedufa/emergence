"""Diagnostic copies of eight unranked living UIDs per challenge entrant.

Rank by SHA-256 of d4/subjects/v1/seed/uid. Retain all ages and deaths.
Hidden arms shift quality 16 columns. Others keep native hazards. All
arms isolate in place with unpooled fees and ordinary post-action energy.
Intervention triggers count challenge events only. first_change is a
zero-based decision relative to challenge entry, -1 if unchanged. Trials
and their subjects share ancestry. The sampling unit remains the origin.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import select
from struct import unpack_from
import subprocess
import time

from . import run as r

TRIALS = ('intact', 'sham', 'latest', 'harm', 'movement')


def sample(frame, seed, n):
    """Read the verified W32 layout directly, independent of the C++ sampler."""
    ids = unpack_from('<512Q', frame, 32000)
    mask = int.from_bytes(frame[31936:32000], 'little')
    roster = [(j, uid) for j, uid in enumerate(ids) if mask >> j & 1]
    r.require(len(roster) == n == len({uid for _, uid in roster}), 'roster')
    return sorted(roster, key=lambda x: (sha256(f'd4/subjects/v1/{seed}/{x[1]}'.encode()).digest(),
                                         x[1]))[:8]


def audit(raw, frame, row, roster):
    lines = iter(raw.decode('ascii').splitlines())
    records = []
    for j, uid in roster:
        tag, *meta = next(lines).split()
        slot, identity, age, life, width, loops = map(int, meta)
        r.require(tag == 'uid' and (slot, identity) == (j, uid) and 0 <= age <= life and
                  age == unpack_from('<H', frame, 26816+2*j)[0] and 0 <= loops <= width <= 6, 'uid')
        site = unpack_from('<H', frame, 23744+2*j)[0]
        e0 = unpack_from('<h', frame, 24768+2*j)[0]
        h0 = unpack_from('<h', frame, 25792+2*j)[0]
        stock = unpack_from('<H', frame, 2240+2*site)[0]
        base, fees = [], {}
        for code, trial in enumerate(TRIALS):
            r.require(next(lines) == f'arm {code}', 'branch order')
            e, hp, pos, alive, prev, moving = e0, h0, site, 1, 0, False
            paid = earned = lost = gathers = feedback = spoiled = travel = moves = attacks = 0
            triggers = altered = risk = 0
            first = factual = changed = prior = -1
            tape = []
            while alive and len(tape) < 128:
                step = list(map(int, next(lines).split()))
                t, start, offered, before, fee, bad, cut, diff = step[:8]
                scores = step[8:15]
                act, amount, extra, dest, after, health, live = step[15:]
                mute = trial == 'latest' or (trial == 'harm' and prev < 0) or (
                    trial == 'movement' and moving)
                r.require((t, start, before, cut) == (len(tape), pos, e, mute) and diff <= cut
                          and fees.setdefault(t, fee) == fee and fee in (0, 1)
                          and act == scores.index(max(scores)), 'decision')
                if trial != 'intact' and first < 0:
                    ref = base[t]
                    r.require(step[:6] == ref[:6] and (cut or scores == ref[8:15]), 'unmatched copy')
                    if act != ref[15]:
                        r.require(cut and diff, 'first difference')
                        first, factual, changed = t, ref[15], act
                        prior = 1 if prev < 0 else 2 if moving else 0
                moving = act in (1, 2, 3, 4)
                r.require((1 <= extra <= 5 if moving else not extra and start == dest)
                          and (abs(amount) <= min(offered, 7) if act == 5 else not amount)
                          and (not amount or bad == (amount < 0)) and health <= hp
                          and after == e-fee-(act != 0)-extra+amount
                          and live == (health > 0 and after > 0 and age+t+1 <= life), 'ledger')
                gathers += act == 5
                attacks += act == 6
                moves += moving
                travel += moving+extra
                earned += max(amount, 0)
                lost += max(-amount, 0)
                feedback += bool(amount and live)
                spoiled += amount < 0 and live
                paid += fee
                triggers += cut
                altered += diff
                risk += bad
                tape.append(step)
                pos, e, hp, alive, prev = dest, after, health, live, amount
            if trial == 'intact':
                base = tape
            r.require((trial != 'sham' or tape == base) and (first >= 0 or len(tape) == len(base))
                      and e == e0+earned-lost-paid-gathers-attacks-travel, 'terminal mismatch')
            records.append(dict(seed=row['seed'], arm=row['arm'], field=row['field'], slot=j,
                         uid=uid, age=age, life=life, width=width, loops=loops, trial=trial,
                         site=site, stock=stock, offered=tape[0][2], starting_energy=e0,
                         starting_health=h0, first_action=tape[0][15], ticks=len(tape), alive=alive,
                         energy=e, living_energy=e*alive, health=hp, expired=int(age+len(tape)>life),
                         paid=paid, gathers=gathers, moves=moves, travel=travel, attack_attempts=attacks,
                         earned=earned, lost=lost, risk=risk, feedback=feedback, spoiled=spoiled,
                         triggers=triggers, altered=altered, first_change=first,
                         factual=factual, changed=changed, prior=prior))
    r.require(next(lines, None) is None, 'extra case')
    return records


def collect(exe, work, row):
    seed, arm = row['seed'], row['arm']
    dest = work/f'{seed}-{arm}'
    dest.mkdir()
    cmd = [exe, dest, seed, row['field'], str(r.ARMS.index(arm))]
    with (dest/'errors').open('xb') as err, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err) as proc:
        try:
            r.require(select.select([proc.stdout], [], [], 720)[0] and
                      proc.stdout.readline() == f"ready {row['entry_active']}\n".encode(), 'prefix')
            for name in ('prefix', 'entry', 'entry.prior'):
                key = name.replace('.', '_')+'_sha256'
                r.require(r.digest(dest/name) == row[key], 'entry drift '+name)
            frame = (dest/'entry').read_bytes()
            roster = sample(frame, seed, int(row['entry_active']))
            raw, _ = proc.communicate(''.join(f'{j} {u}\n' for j, u in roster).encode(), timeout=120)
            (dest/'steps').write_bytes(raw)
            r.require(proc.returncode == 0, 'native assay')
        except BaseException:
            proc.kill()
            raise
    return audit(raw, frame, row, roster), sha256(raw).hexdigest()


def run(parent, work, cohort, mode, jobs, smoke):
    from .follow import read
    r.require(not work.is_relative_to(r.REPO), 'external directory required')
    rows, review = read(parent, cohort)
    entries = [row for row in rows if int(row['entry_active'])]
    if smoke:
        entries = entries[:1]
    work.mkdir(parents=True)
    exe = r.build(work, mode, 'subjects.cpp')
    results, hashes = [], []
    start = time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        for i, (batch, digest) in enumerate(pool.map(lambda row: collect(exe, work, row), entries)):
            results.extend(batch)
            hashes.append(dict(seed=entries[i]['seed'], arm=entries[i]['arm'], sha256=digest))
            print(i+1, '/', len(entries), round(time.monotonic()-start, 1), flush=True)
    if results:
        r.table(work/'subjects.csv', results)
    r.emit(work/'receipt.json', dict(parent=review['results_sha256'], mode=mode, smoke=smoke,
           driver=r.digest(Path(__file__)), sources=r.digest(exe.with_suffix('.sources')),
           binary=r.digest(exe), jobs=jobs, tapes=hashes, prefix_ticks=57600*len(entries),
           assay_ticks=sum(x['ticks'] for x in results), seconds=time.monotonic()-start))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('cohort', choices=r.COHORTS)
    cli.add_argument('--mode', choices=('main', 'alt'), default='main')
    cli.add_argument('--jobs', choices=range(1, 10), type=int, default=6)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    run(args.parent.resolve(), args.work.resolve(), args.cohort, args.mode, args.jobs, args.smoke)
