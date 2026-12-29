"""Cross-check the exported split witnesses and all 168 edit rows."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

if __package__:
    from .test_order import raw, verify_files
    from .examine import HERE, check
else:
    from test_order import raw, verify_files
    from examine import HERE, check


def independent(code, pair, k):
    replies = [[raw(code, story, k, n) for story in pair] for n in range(1, 6)]
    flat = [value for row in replies for value in row]
    if None in flat:
        return 'unavailable'
    if any(v[2] != 1 for v in flat):
        return 'preference'
    if any(v[3] != 1 for v in flat):
        return 'reward'
    values = {(x[-1], y[-1]) for x, y in replies}
    if len(values) > 1:
        return 'mixed'
    return {(1, 1): 'keep_both', (-1, -1): 'switch_both',
            (1, -1): 'target', (-1, 1): 'reverse'}.get(values.pop(), 'nonselective')


def edits(root, output):
    with (root/'first'/'draws.csv').open() as source:
        original, = [x['code'] for x in csv.DictReader(source)
                     if x['pool'] == '13000136' and x['arm'] == 'after']
    summary = json.loads((output/'edits.json').read_text())
    check(summary['base'] == original and summary['food'] == 'A', 'original placement')
    packed = int(original[::-1], 8)
    clean = {'removed_order': [], 'removed_timing': []}
    by_name = {'original': original}
    timing, older = ('G-GL', 'GG-L'), ('GL-GL.GGL', 'GG-GL.LGL')
    check(independent(original, timing, 0) == independent(original, older, 0) == 'target',
          'original did not pass')
    with (output/'edits.csv').open() as source:
        rows = list(csv.DictReader(source))
    check(list(range(168)) == [int(x['bit']) for x in rows], 'bit inventory')
    accepted = 0
    for bit, row in enumerate(rows):
        code = format(packed ^ (1 << bit), '056o')[::-1]
        digit = int(row['digit'])
        check(row['old'] == original[digit] and row['new'] == code[digit], 'bit mapping')
        if any(c in '25' for c in code[:8]):
            check(row['result'] == row['placement'] == row['older_order'] == 'rejected', 'rejection')
            continue
        accepted += 1
        a, b = [independent(code, pair, 0) for pair in (timing, older)]
        check((row['placement'], row['older_order']) == (a, b), 'probe labels')
        label = 'other'
        if a == b == 'target':
            label = 'retained_both'
        elif a == 'target' and b in ('keep_both', 'switch_both'):
            label = 'removed_order'
        elif b == 'target' and a in ('keep_both', 'switch_both'):
            label = 'removed_timing'
        check(row['result'] == label, 'separation label')
        if label in clean:
            clean[label].append(bit)
            by_name.setdefault(label, code)
    check(accepted == 160 and clean == {'removed_order': [100], 'removed_timing': [67]},
          'observed first-cohort bit effects')
    for key in clean:
        check(summary['first'][key]['code'] == by_name[key], 'edit witness')
    with (output/'traces.csv').open() as source:
        trace = list(csv.DictReader(source))
    expected = {(name, text, n) for name in by_name for text in timing+older for n in range(1, 6)}
    for row in trace:
        name, text, n = row['copy'], row['history'], int(row['gap'])
        expected.remove((name, text, n))
        z, e, _, _, preference = raw(by_name[name], text, 0, n)
        check(int(row['rows'][-2]) == z and int(row['energy']) == e, 'pre-loss state and energy')
        check(row['next'] == ('A' if preference == 1 else 'B'), 'trace readout')
    check(not expected, 'missing trace')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=HERE.parent)
    cli.add_argument('--out', type=Path, default=HERE)
    cli.add_argument('--first', action='store_true')
    args = cli.parse_args()
    count = verify_files(args.root, args.out, args.first)
    edits(args.root, args.out)
    print(f'Checked {count} split witnesses, 168 edits and 60 trajectories')
