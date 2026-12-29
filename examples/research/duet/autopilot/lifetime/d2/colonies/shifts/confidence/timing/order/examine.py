"""Measure voluntary responses to earlier payment order at fixed pause timing."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from fractions import Fraction as F
from functools import lru_cache
import io
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ('between', 'after')
START = {'first': 13000000, 'repeat': 14000000}
PRIMARY = ('L-G', 'G-L')   # common gain and diagnostic loss are appended at replay
LEVELS = ('voluntary', 'preference', 'reward', 'distinct', 'target',
          'reverse', 'both_keep', 'both_switch')
FOODS = (0, 2)
KINDS = ('primary', 'no_pause', 'pause')


def check(ok, text):
    if not ok:
        raise ValueError(text)


def transition(arm, pause, prior):
    check(arm in ARMS, 'unknown timing rule')
    risk = F(0)
    if pause == (arm == 'after'):
        risk = F(5, 32) if pause else F(5, 128)
    return prior + risk*(1-2*prior)


@lru_cache(maxsize=None)
def observer(arm, prefix):
    """Payment probabilities immediately before loss, after loss, and after gain."""
    prior = F(1, 2)
    waiting = False
    for event in prefix+'G':
        if event == '-':
            waiting = True
            continue
        p = transition(arm, waiting, prior)
        waiting = False
        if event == 'G':
            prior = 7*p/(1+6*p)
        elif event == 'L':
            prior = p/(7-6*p)
        else:
            check(event == '.', 'unknown history event')
            prior = p
    x = transition(arm, False, prior)
    loss = transition(arm, False, x/(7-6*x))
    gain = transition(arm, False, 7*x/(1+6*x))
    return tuple(F(1, 8)+F(3, 4)*v for v in (x, loss, gain))


def eligible(arm, prefix):
    before, loss, gain = observer(arm, prefix)
    if min(before, gain) <= F(53, 100):
        return 0
    return int(loss > F(53, 100)) - int(loss < F(47, 100))


@lru_cache(maxsize=None)
def candidates(arm):
    """Build the complete calibrated bank before consulting controller behavior."""
    bank = {'primary': (PRIMARY,), 'no_pause': [], 'pause': []}
    for size in range(2, 6):
        for pos in range(size):
            for waits in ([0] if not pos else range(1, min(4, 8-size)+1)):
                for gap in range(size+1):
                    groups = defaultdict(list)
                    for meals in product('GL', repeat=size):
                        prefix = ''.join(y + '-'*(j == gap) + '.'*(waits*(j == pos))
                                         for j, y in enumerate(meals, 1))
                        direction = eligible(arm, prefix)
                        if direction:
                            groups[meals.count('G'), direction].append(prefix)
                    for wins in range(1, size):
                        for high, low in product(groups[wins, 1], groups[wins, -1]):
                            bank['pause' if gap else 'no_pause'].append(
                                (size+waits+2, size, pos, gap, high, low))
    for k in ('no_pause', 'pause'):
        bank[k] = tuple((high, low) for *_, high, low in sorted(bank[k]))
    return bank


def machine(code):
    check(len(code) == 56 and set(code) <= set('01234567') and
          not set(code[:8]).intersection('25'), 'invalid table')
    raw = tuple(map(int, code))
    return tuple(tuple(((raw[i] >> k) & 1, raw[8+6*i+2*k], raw[9+6*i+2*k])
                       for k in range(3)) for i in range(8))


def preference(table, z, k):
    return int(table[z][k][0])-int(table[z][2-k][0])


def begin(table, history, k, delay):
    z, energy = 0, 64
    for event in history.replace('-', '_'*delay):
        cue = 1 if event == '_' else 2-k if event == '.' else k
        grab, loss, win = table[z][cue]
        if grab != (event in 'GL'):
            return None
        z = win if event == 'G' else loss
        energy += 9 if event == 'G' else -10 if event == 'L' else -1
        check(energy > 0, 'lethal prefix')
    return z, energy


def timing(table):
    for k in FOODS:
        ok = True
        for delay in range(1, 6):
            for story, wanted in (('G-GL', 1), ('GG-L', -1)):
                path = begin(table, story, k, delay)
                if path is None or preference(table, path[0], k) != wanted:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return True
    return False


def path(table, prefix, k):
    before = gain = True
    decisions, states, balances = [], [], []
    for delay in (range(1, 6) if '-' in prefix else (0,)):
        result = begin(table, prefix+'G', k, delay)
        if result is None:
            return None
        z, e = result
        grab, lose, win = table[z][k]
        if not grab:
            return None
        check(e > 10, 'lethal diagnostic')
        before &= preference(table, z, k) == 1
        gain &= preference(table, win, k) == 1
        decisions.append(preference(table, lose, k))
        states.append(z)
        balances.append(e-10)
    return before, gain, decisions, states, balances


def classify(table, arm):
    """Every flag must be witnessed by a fixed pair and food at all tested delays."""
    memo = {}
    flags, witnesses = {}, {}
    for kind, bank in candidates(arm).items():
        hits = set()
        for high, low in bank:
            for k in FOODS:
                if not table[0][k][0]:
                    continue
                for prefix in (high, low):
                    if (prefix, k) not in memo:
                        memo[prefix, k] = path(table, prefix, k)
                a, b = memo[high, k], memo[low, k]
                if a is None or b is None:
                    continue
                check(a[4] == b[4], 'unequal energy')
                hits.add('voluntary')
                if not a[0] or not b[0]:
                    continue
                hits.add('preference')
                if not a[1] or not b[1]:
                    continue
                hits.add('reward')
                states = list(zip(a[3], b[3], strict=True))
                if all(x != y for x, y in states):
                    hits.add('distinct')
                choices = set(zip(a[2], b[2], strict=True))
                if len(choices) != 1:
                    continue
                first, second = choices.pop()
                if not first or not second:
                    continue
                label = {(1, -1): 'target', (-1, 1): 'reverse',
                         (1, 1): 'both_keep', (-1, -1): 'both_switch'}[first, second]
                hits.add(label)
                if label in ('target', 'reverse') and (kind, label) not in witnesses:
                    for x, y in states:
                        # Give each pre-loss copy only the other's private row.
                        swapped = tuple(preference(table, table[z][k][1], k) for z in (y, x))
                        check(x != y and swapped == (second, first), 'loss-state exchange')
                    packed = [''.join(map(str, v)) for v in (a[3], b[3])]
                    witnesses[kind, label] = ('A' if k == 0 else 'B', high+'GL', low+'GL', *packed)
        flags[kind] = hits
    return flags, witnesses


def control(k=0, ablate=False):
    """Isolated eight-row instrument check, never inserted into a population."""
    rows = [1 << k]*7 + [1 << (2-k)] + [0]*48
    for i, (loss, win, wait) in enumerate(((1, 2, 0), (0, 5, 1), (0, 4, 3),
                                         (4 if ablate else 6, 5, 3), (7, 5, 6),
                                         (4, 5, 5), (7, 6, 6), (0, 0, 7))):
        rows[8+6*i+2*k:10+6*i+2*k] = [loss, win]
        rows[10+6*i] = wait
    return ''.join(map(str, rows))


def verify():
    controls = {}
    for k in FOODS:
        for ablate in (False, True):
            code = control(k, ablate)
            t = machine(code)
            flags, _ = classify(t, 'after')
            check(timing(t), 'designed placement')
            check(('target' in flags['primary']) != ablate, 'designed order')
            check(('both_keep' in flags['primary']) == ablate, 'designed ablation')
            controls[('A' if not k else 'B')+('_edited' if ablate else '')] = code
    return controls


def load_draws(root, cohort):
    seen = set()
    with (root/cohort/'draws.csv').open(newline='') as source:
        for record in csv.DictReader(source):
            i, arm = int(record['pool']), record['arm']
            count, rank = int(record['live']), int(record['rank'])
            code, placed = record['code'], int(record['early_keep'])
            check((i, arm) not in seen and placed in (0, 1), 'duplicate or invalid draw')
            seen.add((i, arm))
            check((code == '-' and not placed and count == 0 and rank == -1) or
                  (code != '-' and 0 <= rank < count <= 256), 'missing or malformed occupant')
            yield i, arm, code, bool(placed)
    check(seen == set(product(range(START[cohort], START[cohort]+512), ARMS)),
          'incorrect draw coverage')


def totals(data):
    def group(rows):
        out = dict(assigned=len(rows), living=sum(x[2] != '-' for x in rows))
        for kind in KINDS:
            out[kind] = {k: sum(k in x[4][kind] for x in rows) for k in LEVELS}
        return out
    stats = {}
    for arm in ARMS:
        subset = [x for x in data if x[1] == arm]
        stats[arm] = dict(all_draws=group(subset), ggl=group([x for x in subset if x[3]]))
    return stats


def generate(root=HERE.parent, first=False):
    meta = dict(controls=verify(), banks={}, primary={}, results={})
    for arm in ARMS:
        meta['banks'][arm] = {k: len(v) for k, v in candidates(arm).items()}
        meta['primary'][arm] = {s+'GL': list(map(float, observer(arm, s))) for s in PRIMARY}

    counts, records = io.StringIO(), io.StringIO()
    flags = csv.writer(counts, lineterminator='\n')
    flags.writerow(['pool', 'arm', 'living', 'ggl', *(k+'_'+v for k in KINDS for v in LEVELS)])
    examples = csv.writer(records, lineterminator='\n')
    examples.writerow(['pool', 'arm', 'test', 'response', 'food', 'first', 'second',
                       'row_first', 'row_second', 'pay_first', 'pay_second'])
    all_rows = []
    for cohort in (['first'] if first else START):
        data = []
        for i, arm, code, placed in load_draws(root, cohort):
            if code == '-':
                hits, cases = {k: set() for k in KINDS}, {}
            else:
                t = machine(code)
                check(timing(t) == placed, 'placement mismatch')
                hits, cases = classify(t, arm)
            data.append((i, arm, code, placed, hits))
            flags.writerow([i, arm, int(code != '-'), int(placed),
                            *(int(k in hits[kind]) for kind in KINDS for k in LEVELS)])
            for (kind, label), item in cases.items():
                probabilities = [round(float(observer(arm, story[:-2])[1]), 9)
                                 for story in item[1:3]]
                examples.writerow([i, arm, kind, label, *item, *probabilities])
        meta['results'][cohort] = totals(data)
        all_rows.extend(data)
    if not first:
        meta['results']['pooled'] = totals(all_rows)
    return {'outcomes.json': json.dumps(meta, indent=2, sort_keys=True)+'\n',
            'flags.csv': counts.getvalue(), 'witnesses.csv': records.getvalue()}


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=HERE.parent)
    cli.add_argument('--out', type=Path, default=HERE)
    cli.add_argument('--first', action='store_true')
    cli.add_argument('--write', action='store_true')
    args = cli.parse_args()
    if args.write:
        args.out.mkdir(parents=True, exist_ok=True)
    for name, result in generate(args.root, args.first).items():
        target = args.out/name
        if args.write:
            target.write_bytes(result.encode('ascii'))
        check(result.encode('ascii') == target.read_bytes(), name+' differs')
        print(name, len(result))
