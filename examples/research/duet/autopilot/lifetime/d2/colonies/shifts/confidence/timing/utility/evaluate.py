"""Frozen exposure and feedback comparison for voluntary GGL controllers."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import io
import json
from math import sqrt
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
ARMS = ('between', 'after')
STARTS = {'first': 13000000, 'repeat': 14000000}
HORIZON, COUNT, LIMIT = 192, 2048, 8
STREAMS = ('schedule', 'payment', 'decoy', 'shuffle')
SEEDS = (56000000, 56100000, 56200000, 56300000)
GROUPS = ('all', 'lt2', 'ge2')
FEEDBACK = ('true', 'decoy', 'shuffle')
FIELDS = ('correct', 'net', 'reached', 'alive', 'reached_second',
          'first_correct', 'first_reached', 'second_correct', 'second_reached')
GAPS = ('accuracy_pp', 'accuracy_se_pp', 'net', 'net_se')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def machine(code):
    """Eight masks, then one pair of destinations per cue and row."""
    check(len(code) == 56 and set(code) <= set('01234567') and
          not set(code[:8]).intersection('25'), 'invalid code')
    raw = tuple(map(int, code))
    return tuple(tuple(((raw[i] >> k) & 1, raw[8+6*i+2*k], raw[9+6*i+2*k])
                       for k in range(3)) for i in range(8))


def placement(table, food):
    """Take GGL voluntarily. Prefer food only for a pause after the first G."""
    for gap in range(1, 6):
        for position in (1, 2):
            z = 0
            for i, win in enumerate((True, True, False)):
                if i == position:
                    for _ in range(gap):
                        take, z, _ = table[z][1]
                        if take:
                            return False
                take, low, high = table[z][food]
                if not take:
                    return False
                z = high if win else low
            expected = food if position == 1 else 2-food
            if not table[z][expected][0] or table[z][2-expected][0]:
                return False
    return True


@dataclass(frozen=True)
class Example:
    pool: int
    arm: str
    occupants: int
    code: str


def read_candidates(paths):
    check(len(paths) == 2, 'supply first and repeat placement files')
    for path, base in zip(paths, STARTS.values(), strict=True):
        parts=[Path(path)/f'placement-{i}.csv' for i in range(4)] if Path(path).is_dir() else [path]
        for path in parts:
            with Path(path).open(newline='') as source:
                rows = csv.DictReader(source)
                required = {'pool', 'arm', 'probe', 'direction', 'occupants', 'code', 'foods', 'meals'}
                check(required <= set(rows.fieldnames or ()), 'placement columns')
                for row in rows:
                    pool, arm = int(row['pool']), row['arm']
                    check(base <= pool < base + 512 and arm in ARMS, 'unexpected pool or arm')
                    if (row['probe'], row['direction']) != ('GGL', 'early_keep'):
                        continue
                    check(row['foods'] in ('AAA', 'BBB') and row['meals'] == 'GGL', 'history')
                    check(placement(machine(row['code']), 0 if row['foods'] == 'AAA' else 2),
                          'reported placement could not be replayed')
                    yield Example(pool, arm, int(row['occupants']), row['code'])


def rank(row):
    key = f'placement-utility-v1/{row.arm.title()}/{row.pool}'
    return sha256(key.encode('ascii')).hexdigest(), row.pool


def select(candidates):
    strata, selected, report = defaultdict(list), [], {}
    seen = set()
    for x in candidates:
        check(x.arm in ARMS and 1 <= x.occupants <= 256, 'invalid representative')
        cohort = next((name for name, a in STARTS.items() if a <= x.pool < a+512), None)
        check(cohort is not None, 'unregistered pool')
        key = (x.arm, x.pool, x.code)
        check(key not in seen, 'duplicate controller')
        seen.add(key)
        t = machine(x.code)
        check(any(placement(t, k) for k in (0, 2)), 'expected a qualifying controller')
        strata[cohort, x.arm, x.pool].append(x)
    for name in STARTS:
        report[name] = {}
        for arm in ARMS:
            winners = []
            for (cohort, label, _), group in strata.items():
                if (cohort, label) == (name, arm):
                    check(sum(t.occupants for t in group) <= 256, 'impossible census')
                    winners.append(min(group, key=lambda x: (-x.occupants, x.code)))
            chosen = sorted(winners, key=rank)[:LIMIT]
            selected.extend(chosen)
            report[name][arm] = dict(qualifying_pools=len(winners), selected=len(chosen))
    return selected, report


def seeds(path=None):
    if path is None:
        return [tuple(x+i for x in SEEDS) for i in range(COUNT)]
    with Path(path).open(newline='') as source:
        reader = csv.DictReader(source)
        check(reader.fieldnames == list(STREAMS), 'seed columns')
        return [tuple(int(row[k]) for k in STREAMS) for row in reader]


@dataclass(frozen=True)
class Life:
    events: tuple
    switches: tuple  # zero-indexed signed offers, excludes initialization
    windows: tuple


@lru_cache(maxsize=128)
def event(cue, true, decoy, shuffled, period):
    return cue, true, decoy, shuffled, period


BLANK = event(1, False, False, False, 0)


def tape(assignment, arm):
    """Prepare a complete schedule before allowing any action or death."""
    check(arm in ARMS, 'unknown test ecology')
    draw, real, alt, perm = (Random(i) for i in assignment)
    sign, decoy = real.randrange(2), alt.randrange(2)
    switches, offers, shuffled = [], [], []
    gap = 0
    for i in range(HORIZON):
        if not i:
            limit = 16
        elif arm == 'after':
            limit = 80 if gap else 0
        else:
            limit = 0 if gap else 20
        if real.randrange(512) < limit:
            sign ^= 1
            if i:
                switches.append(i)
        if alt.randrange(512) < limit:
            decoy ^= 1
        cue = draw.randrange(2)
        good = cue == (sign ^ (real.randrange(8) == 0))
        other = cue == (decoy ^ (alt.randrange(8) == 0))
        offers.append((gap, 2*cue, good, other))
        shuffled.append(good)
        if i+1 < HORIZON:
            gap = 1 + draw.randrange(5) if draw.randrange(5) == 0 else 0
    perm.shuffle(shuffled)
    periods = [0]*HORIZON
    sizes = [0, 0]
    for j, begin in enumerate(switches[:2]):
        end = switches[j+1] if j+1 < len(switches) else HORIZON
        sizes[j] = min(12, end-begin)
        periods[begin:begin+sizes[j]] = [j+1]*sizes[j]
    steps = []
    for i, (gap, cue, good, other) in enumerate(offers):
        steps.extend([BLANK]*gap)
        steps.append(event(cue, good, other, shuffled[i], periods[i]))
    return Life(tuple(steps), tuple(switches), tuple(sizes))


def alternatives():
    """Simple directional rules plus two policies independent of direction."""
    specs = [('fixed', 1), ('immediate', 1), ('two_losses', 2),
             ('strength', 2), ('strength', 3), ('strength', 4), ('gap_reset', 2)]
    for initial in (0, 2):
        for mode, threshold in specs:
            table = []
            for side in (initial, 2-initial):
                start, flip = len(table), threshold-len(table)
                for j in range(threshold):
                    z = start + j
                    lose, win = z, z
                    if mode == 'immediate':
                        lose = flip
                    elif mode == 'two_losses':
                        lose, win = (z+1 if j == 0 else flip), start
                    elif mode in ('strength', 'gap_reset'):
                        lose = start if j+1 == threshold else flip
                        win = min(z+1, start+threshold-1)
                    row = [(0, z, z)]*3
                    row[side] = (1, lose, win)
                    if mode == 'gap_reset':
                        row[1] = (0, start, start)
                    table.append(tuple(row))
            yield f'{mode}_{threshold}_{"AB"[initial//2]}', tuple(table)
    yield 'take_signed', (((1, 0, 0), (0, 0, 0), (1, 0, 0)),)
    yield 'refuse', (((0, 0, 0),)*3,)


def play(table, life, mode='true'):
    """Only the transition sees the altered bit. Physical payoff is invariant."""
    feedback = FEEDBACK.index(mode)+1
    z, energy, reached = 0, 64, 0
    correct, counts = [0, 0, 0], [0, 0, 0]
    for step in life.events:
        cue, good, _, _, period = step
        take, loss, gain = table[z][cue]
        if cue != 1:
            reached += 1
            counts[period] += 1
            correct[period] += take == good
        energy += (9 if good else -10) if take else -1
        if energy <= 0:
            break
        z = gain if take and step[feedback] else loss
    second = len(life.switches) >= 2 and reached > life.switches[1]
    return (sum(correct), energy-64, reached, int(energy > 0), int(second),
            correct[1], counts[1], correct[2], counts[2])


@dataclass
class Scores:
    totals: tuple
    pairs: list


def assess(table, lives, mode='true'):
    by_group = {k: [] for k in GROUPS}
    for life in lives:
        score = play(table, life, mode)
        by_group['all'].append(score)
        by_group['ge2' if len(life.switches) >= 2 else 'lt2'].append(score)
    out = {}
    for key, group in by_group.items():
        if group:
            out[key] = Scores(tuple(map(sum, zip(*group))), [(v[0], v[1]) for v in group])
    return out


def compare(actual, control):
    n = len(actual.pairs)
    check(n and n == len(control.pairs), 'unmatched lives')
    result = []
    for field, scale in ((0, 100/HORIZON), (1, 1)):
        s = actual.totals[field] - control.totals[field]
        ss = sum((x[field]-y[field])**2 for x, y in zip(actual.pairs, control.pairs, strict=True))
        result.append(round(scale*s/n, 6))
        result.append(round(scale*sqrt((n*ss-s*s)/(n-1))/n, 6) if n > 1 else '')
    return result


def summarize(contrasts):
    if not contrasts:
        return dict(n=0)
    names = ('accuracy_pp', 'net')
    means = {k+'_'+metric: round(sum(c[k+'_'+metric] for c in contrasts)/len(contrasts), 6)
             for k in ('decoy', 'shuffle', 'best') for metric in names}
    return dict(n=len(contrasts), pass_count=sum(c['passes'] for c in contrasts),
                pass_fraction=round(sum(c['passes'] for c in contrasts)/len(contrasts), 6),
                mean_advantages=means)


def evaluate(candidates, assignments):
    """Return all evidence as strings. Inputs can be supplied directly for tests."""
    selected, report = select(candidates)
    check(bool(assignments) and all(len(row) == 4 for row in assignments), 'seed shape')
    flat = [v for row in assignments for v in row]
    check(all(isinstance(s, int) and s >= 0 for s in flat) and len(flat) == len(set(flat)),
          'seed overlap or negative seed')
    results = dict(selection=report, lives=len(assignments), offers=HORIZON,
                   frozen_seeds=assignments == seeds(), schedules={}, comparisons={})
    files = {}

    def writer(name, fields):
        files[name] = io.StringIO()
        out = csv.writer(files[name], lineterminator='\n')
        out.writerow(fields)
        return out

    ids = ['pool', 'arm', 'test', 'group']
    chosen = writer('selected.csv', ['pool', 'arm', 'occupants', 'code', 'selection_hash'])
    for row in selected:
        chosen.writerow([row.pool, row.arm, row.occupants, row.code, rank(row)[0]])
    scores = writer('scores.csv', [*ids, 'policy', 'starts', 'scheduled', 'first_scheduled',
                                   'second_scheduled', *FIELDS])
    columns = [*ids, 'best_accuracy_policy', 'best_net_policy',
               *(k+'_'+m for k in ('decoy', 'shuffle', 'best') for m in GAPS), 'passes']
    gaps = writer('contrasts.csv', columns)
    for test in ARMS:
        lives = [tape(row, test) for row in assignments]
        groups = {}
        for key in GROUPS:
            subset = [x for x in lives if key == 'all' or (len(x.switches) >= 2) == (key == 'ge2')]
            if subset:
                groups[key] = [len(subset), len(subset)*HORIZON,
                               *(sum(x.windows[i] for x in subset) for i in (0, 1))]
        results['schedules'][test] = dict(starts={k: groups[k][0] if k in groups else 0 for k in GROUPS},
                                          switches=sum(len(x.switches) for x in lives))
        rivals = {name: assess(table, lives) for name, table in alternatives()}
        for name, values in rivals.items():
            for key, value in values.items():
                scores.writerow(['', '', test, key, name, *groups[key], *value.totals])
        contrasts = defaultdict(list)
        for row in selected:
            table = machine(row.code)
            values = {mode: assess(table, lives, mode) for mode in FEEDBACK}
            for key in groups:
                labels = [row.pool, row.arm, test, key]
                for mode, rec in values.items():
                    scores.writerow([*labels, mode, *groups[key], *rec[key].totals])
                top = [min(rivals, key=lambda name: (-rivals[name][key].totals[i], name)) for i in (0, 1)]
                actual, decoy, shuffle = [values[mode][key] for mode in FEEDBACK]
                best_acc, best_net = [rivals[name][key] for name in top]
                passes = int(10*(actual.totals[0]-max(decoy.totals[0], best_acc.totals[0])) >= groups[key][1]
                             and actual.totals[1] > max(decoy.totals[1], best_net.totals[1]))
                record = [*labels, *top, *compare(actual, decoy), *compare(actual, shuffle),
                          *compare(actual, best_acc)[:2], *compare(actual, best_net)[2:], passes]
                gaps.writerow(record)
                contrasts[row.arm, key].append(dict(zip(columns, record, strict=True)))
        results['comparisons'][test] = {arm: {k: summarize(contrasts[arm, k]) for k in GROUPS}
                                        for arm in ARMS}
    return {'summary.json': json.dumps(results, sort_keys=True, indent=2)+'\n',
            **{name: data.getvalue() for name, data in files.items()}}


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('paths', nargs='*', type=Path)
    cli.add_argument('--seeds', type=Path)
    cli.add_argument('--out', type=Path, default=HERE)
    cli.add_argument('--write', action='store_true')
    args = cli.parse_args()
    paths = args.paths or [HERE.parent/k for k in STARTS]
    check(not args.seeds or args.out.resolve() != HERE.resolve(), 'use a separate --out for custom seeds')
    if args.write:
        args.out.mkdir(parents=True, exist_ok=True)
    for name, text in evaluate(read_candidates(paths), seeds(args.seeds)).items():
        dest = args.out/name
        if args.write:
            dest.write_bytes(text.encode('ascii'))
        check(dest.read_bytes() == text.encode('ascii'), name+' differs')
        print(name, len(text), sha256(text.encode('ascii')).hexdigest())
