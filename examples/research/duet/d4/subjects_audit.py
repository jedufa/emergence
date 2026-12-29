"""Reconstruct private paths independently from W32 entry bytes.

On each intact decision immediately after a survived spoiled harvest,
replace the preceding energy loss by an equal gain at that one readout.
Compare the private input alone, current energy bin alone and both.
All other scores and observations remain factual. No branch is advanced
and this diagnostic estimates neither lifetime outcomes nor learning.
"""
import argparse
import csv
import json
from pathlib import Path
from struct import unpack_from

from . import subjects as s
from .follow import read
from .run import COHORTS, REPO, digest, require, table


def sign(v):
    return int(v > 0)-int(v < 0)


def length(n):
    return n*(n+9)


def decode(frame):
    """The variable tail of experience/bias/replay.cpp follows living slot order."""
    pos, roster = 265472, {}
    alive = int.from_bytes(frame[31936:32000], 'little')
    for j in range(512):
        if not (alive >> j & 1):
            continue
        strands = []
        width = 0
        for _ in range(2):
            n, = unpack_from('<i', frame, pos)
            require(0 <= n <= 6, 'width')
            width = max(n, width)
            strands.append(unpack_from(f'<{length(n)}b', frame, pos+4))
            pos += 4+length(n)
        bases = [sum(b[k] for b in strands if k < len(b)) for k in range(length(width))]
        pos += 16  # silent counters
        state = list(unpack_from(f'<{width}i', frame, pos))
        pos += 4*width
        age, = unpack_from('<i', frame, pos)
        latest = unpack_from('<i', frame, pos+4)[0] if age else 0
        pos += 4+4*min(age, 6)+8*min(age, 2)
        roster[j] = bases, state, latest
    require(pos == len(frame), 'memory tail')
    return roster


def replay(frame, roster, raw):
    for line in raw.decode('ascii').splitlines():
        if line.startswith('uid '):
            j, uid, age, life, n, loops = map(int, line.split()[1:])
            b, initial, last = roster[j]
            sense = [sign(b[length(i)]) for i in range(n)]
            links = [[sign(b[length(i)+9+2*k]) for k in range(i+1)] for i in range(n)]
            weights = [unpack_from('<b', frame, 191744+4*(a*4*512+j)+1)[0] for a in range(7)]
            require(n == len(initial) and loops == sum(abs(links[i][i]) for i in range(n)),
                    'circuit dimensions')

            def trait(locus):
                return abs(unpack_from('<h', frame, 249088+2*(512*locus+j))[0])

            def advance(h, x):
                return [max(-1023, min(1023, sense[i]*x+sum(links[i][k]*h[k] for k in range(i+1))))
                        for i in range(n)]

            def motor(h):
                return [96*sum(sign(h[i])*b[length(i)+2+a] for i in range(n)) for a in range(7)]

            require(life == 384+(trait(6) & 127), 'lifespan')
            totals = dict(slot=j, uid=uid, decisions=0, matched_vectors=0, first_changes=0,
                          opportunities=0, raw_state=0, signs=0, private_scores=0,
                          private_choice=0, current_choice=0, joint_choice=0)
            factual = []
            yield totals
        elif line.startswith('arm '):
            branch = int(line.split()[1])
            state, latest, same = initial, last, True
        else:
            t, site, stock, energy, fee, bad, cut, altered, *tail = map(int, line.split())
            act, amount, extra, dest, after, hp, live = tail[7:]
            full = motor(state)
            diff = [u-v for u, v in zip(motor(advance([0]*n, latest)), full)]
            require(altered == bool(cut and any(diff)), 'private contrast')
            if not branch:
                if t and factual[-1][8] < 0:
                    require(energy == latest, 'post-harvest reading')
                    x = min(32767, latest-2*factual[-1][8])
                    alt = advance(previous, x)
                    changed = motor(alt)
                    scores = [a+y-z for a, y, z in zip(tail[:7], changed, full)]
                    delta = min(127, x//8-16)-min(127, energy//8-16)
                    current = [v+delta*w for v, w in zip(tail[:7], weights)]
                    joint = [v+delta*w for v, w in zip(scores, weights)]
                    totals['opportunities'] += 1
                    totals['raw_state'] += state != alt
                    totals['signs'] += list(map(sign, state)) != list(map(sign, alt))
                    totals['private_scores'] += changed != full
                    for k, values in [('private', scores), ('current', current), ('joint', joint)]:
                        totals[k+'_choice'] += values.index(max(values)) != act
                factual.append(tail)
                previous = state
            elif same:
                require([a-b for a, b in zip(tail[:7], factual[t][:7])] == [cut*x for x in diff],
                        'matched score difference')
                same = act == factual[t][7]
                totals['matched_vectors'] += 1
                totals['first_changes'] += int(not same)
            if act == 5:
                require(amount == (1-2*bad)*min(stock, 4+(trait(2)&3)), 'uptake')
            if act in (1, 2, 3, 4):
                require(extra == 1+frame[21696+dest]+(trait(1)&1), 'travel')
            if live:
                state, latest = advance(state, after), after
            totals['decisions'] += 1


def run(parent, work, cohort):
    rows, review = read(parent, cohort)
    receipt = json.loads((work/'receipt.json').read_text())
    require(not work.is_relative_to(REPO) and not receipt['smoke'] and
            receipt['parent'] == review['results_sha256'], 'parent or scope')
    entrants = [row for row in rows if int(row['entry_active'])]
    output, rebuilt = [], []
    for row, tape in zip(entrants, receipt['tapes'], strict=True):
        seed, arm = row['seed'], row['arm']
        path = work/f'{seed}-{arm}'
        require(tape == dict(seed=seed, arm=arm, sha256=digest(path/'steps')), 'tape identity')
        for part in ('prefix', 'entry', 'entry.prior'):
            require(digest(path/part) == row[part.replace('.', '_')+'_sha256'], 'frame drift')
        frame, raw = (path/'entry').read_bytes(), (path/'steps').read_bytes()
        sample = s.sample(frame, seed, int(row['entry_active']))
        rebuilt.extend(s.audit(raw, frame, row, sample))
        checks = list(replay(frame, decode(frame), raw))
        require([(v['slot'], v['uid']) for v in checks] == sample, 'sample order')
        output.extend(dict(seed=seed, arm=arm, **v) for v in checks)
    with (work/'subjects.csv').open() as src:
        require(list(csv.DictReader(src)) == [{k: str(v) for k, v in item.items()} for item in rebuilt],
                'record drift')
    require(sum(v['decisions'] for v in output) == receipt['assay_ticks'], 'decision count')
    table(work/'signed.csv', output)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('parent', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('cohort', choices=COHORTS)
    args = cli.parse_args()
    run(args.parent.resolve(), args.work.resolve(), args.cohort)
