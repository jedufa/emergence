"""One fixed first-cohort example, all single-bit proposals, no re-selection."""
from argparse import ArgumentParser
from collections import Counter
import csv
import io
import json
from pathlib import Path

if __package__:
    from . import examine as e
else:
    import examine as e

POOL = 13000136
TIMING = ('G-GL', 'GG-L')
ORDER = ('GL-GL.GGL', 'GG-GL.LGL')
SPLITS = {(1, -1): 'target', (-1, 1): 'reverse',
          (1, 1): 'keep_both', (-1, -1): 'switch_both'}
DIRECTIONS = ('removed_order', 'removed_timing')


def proposal(code, bit):
    e.check(0 <= bit < 168, 'invalid bit')
    digit, mask = divmod(bit, 3)
    old = int(code[digit])
    new = old ^ (1 << mask)
    changed = None if digit < 8 and new in (2, 5) else code[:digit]+str(new)+code[digit+1:]
    return digit, old, new, changed


def probe(table, stories, food):
    pre = reward = True
    pairs = set()
    for gap in range(1, 6):
        outcomes, energy = [], []
        for story in stories:
            result = e.begin(table, story[:-1], food, gap)
            if result is None:
                return 'unavailable', False
            z, balance = result
            take, lose, gain = table[z][food]
            if not take:
                return 'unavailable', False
            e.check(balance > 10, 'lethal test')
            energy.append(balance)
            pre &= e.preference(table, z, food) == 1
            reward &= e.preference(table, gain, food) == 1
            outcomes.append(e.preference(table, lose, food))
        e.check(energy[0] == energy[1], 'unmatched pair')
        pairs.add(tuple(outcomes))
    label = SPLITS.get(next(iter(pairs)), 'nonselective') if len(pairs) == 1 else 'mixed'
    return ('preference' if not pre else 'reward' if not reward else label), label == 'target'


def result(timing, order):
    constant = ('keep_both', 'switch_both')
    if timing == 'target' and order in constant:
        return 'removed_order'
    if timing in constant and order == 'target':
        return 'removed_timing'
    if timing == order == 'target':
        return 'retained_both'
    return 'other'


def analyze(code):
    base = e.machine(code)
    food = next(k for k in e.FOODS if probe(base, TIMING, k)[1])
    timing = probe(base, TIMING, food)[0]
    older = probe(base, ORDER, 0)[0]
    strict = timing == older == 'target'
    counts, by_probe = Counter(), Counter()
    witnesses = {}
    out = io.StringIO()
    rows = csv.writer(out, lineterminator='\n')
    rows.writerow(['bit', 'digit', 'old', 'new', 'placement', 'older_order', 'result'])
    for bit in range(168):
        digit, old, new, changed = proposal(code, bit)
        if changed is None:
            a = b = 'rejected'
            label = 'rejected'
        else:
            t = e.machine(changed)
            a, b = probe(t, TIMING, food)[0], probe(t, ORDER, 0)[0]
            label = result(a, b) if strict else 'unscorable'
            if label in DIRECTIONS and label not in witnesses:
                witnesses[label] = dict(bit=bit, digit=digit, old=old, new=new,
                                        code=changed, placement=a, older_order=b)
        counts[label] += 1
        by_probe[a, b] += 1
        rows.writerow([bit, digit, old, new, a, b, label])
    for key in DIRECTIONS:
        counts.setdefault(key, 0)
    report = dict(pool=POOL, arm='after', base=code, food='A' if not food else 'B',
                  placement=timing, older_order=older, strict=strict,
                  proposed=sum(counts.values()), accepted=168-counts['rejected'],
                  counts=dict(counts), first=witnesses,
                  outcomes={a+'_'+b: n for (a, b), n in by_probe.items()})
    return report, out.getvalue()



def traces(facts):
    """Emit complete state sequences for the original and lowest-bit witnesses."""
    buffer = io.StringIO()
    out = csv.writer(buffer, lineterminator='\n')
    out.writerow(['copy', 'test', 'history', 'gap', 'age', 'energy', 'rows', 'next'])
    copies = [('original', facts['base'])]
    copies.extend((label, rec['code']) for label, rec in facts['first'].items())
    for name, code in copies:
        table = e.machine(code)
        for test, pair, food in [('placement', TIMING, 0 if facts['food'] == 'A' else 2),
                                 ('older_order', ORDER, 0)]:
            for story in pair:
                for gap in range(1, 6):
                    z, energy, sequence = 0, 64, '0'
                    for event in story.replace('-', '_'*gap):
                        cue = {'.': 2-food, '_': 1}.get(event, food)
                        take, lose, win = table[z][cue]
                        e.check(take == (event in 'GL'), 'nonvoluntary trace')
                        z = win if event == 'G' else lose
                        energy += 9 if event == 'G' else -10 if event == 'L' else -1
                        sequence += str(z)
                    preference = e.preference(table, z, 0)
                    out.writerow([name, test, story, gap, len(sequence)-1,
                                  energy, sequence, {1: 'A', -1: 'B', 0: 'tie'}[preference]])
    return buffer.getvalue()


def find(root):
    rows = [code for i, arm, code, placed in e.load_draws(root, 'first')
            if i == POOL and arm == 'after' and placed]
    e.check(len(rows) == 1, 'missing discovery draw')
    return rows[0]


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=e.HERE.parent)
    cli.add_argument('--out', type=Path, default=e.HERE)
    cli.add_argument('--write', action='store_true')
    args = cli.parse_args()
    facts, ledger = analyze(find(args.root))
    if args.write:
        args.out.mkdir(parents=True, exist_ok=True)
    for name, text in [('traces.csv', traces(facts)), ('edits.csv', ledger), ('edits.json', json.dumps(facts, indent=2, sort_keys=True)+'\n')]:
        target = args.out/name
        if args.write:
            target.write_bytes(text.encode('ascii'))
        e.check(target.read_bytes() == text.encode('ascii'), name+' differs')
    print(facts['counts'])
