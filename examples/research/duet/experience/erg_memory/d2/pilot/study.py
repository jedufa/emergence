"""Subtract two six-arm panels differing only on the final pilot condition."""
import argparse
import json
from pathlib import Path

from .. import study as main
from . import design as d

check, v = main.check, main.v


def paired(first, second):
    old, new = (v.check_plan(p) for p in (first, second))
    for k in ('founders', 'prefix_ticks', 'challenge_ticks', 'engine_sha256', 'control_arm',
              'template', 'max_batch_width'):
        check(first[k] == second[k], 'different pilot frame')
    check(len(old) == len(new) == 6 and list(old.items())[:-1] == list(new.items())[:-1],
          'different common arms')
    check(list(old.values())[-1] == main.keys['F'] and list(new.values())[-1] == main.keys['LF'],
          'different final contrast')


def solve(breakdown, delta):
    whole, small, rest = [breakdown[k]['modes']['F'] for k in ('0_792', '0_38', '38_792')]
    check(small['entered'] == small['failed_both'] == 7, 'unexpected pilot entry')
    check(small['bounded_ticks'][0] <= delta <= small['bounded_ticks'][1], 'pilot infeasible')
    other = whole['ticks'] - delta
    check(rest['bounded_ticks'][0] <= other <= rest['bounded_ticks'][1], 'remainder infeasible')
    for key in ('ordinary', 'substituted', 'both', 'entered', 'failed_both'):
        check(small[key] + rest[key] == whole[key], 'entry mismatch')

    def measure(cell, value, size):
        positive = cell['ordinary'] - cell['both']
        negative = cell['substituted'] - cell['both']
        r = main.t.q.duration.contrast(value, cell['entered'], cell['ordinary'], cell['substituted'],
                                       (positive, negative), size)
        return dict(assigned=size, entered=cell['entered'], failures=cell['failed_both'], **r)

    a, b = measure(small, delta, 38), measure(rest, other, 754)
    check(a['joint_failure_ticks_bounds'] == [delta, delta], 'pilot identification')
    check(all(u + w >= z if i == 0 else u + w <= z for i, (u, w, z) in enumerate(zip(
        a['joint_failure_ticks_bounds'], b['joint_failure_ticks_bounds'],
        whole['joint_failure_ticks_bounds'], strict=True))), 'sum bounds')
    return dict(pilot=a, remainder=b, positive_lower=b['joint_failure_ticks_bounds'][0] > 0)


def report(exports=None):
    old, earlier, base = main.verify()
    data = main.report(old, earlier, base)
    check(not data['missing'] and data == v.read(d.HERE.parent / 'results.json'), 'main incomplete')
    extra = v.verify(d.HERE)
    main.previous.joint({**old, **earlier, **base}, extra, order=(d.NAME,))
    a, r = old['intersection']
    b, s = extra[d.NAME]
    check(b == d.plans()[d.NAME] and s['source_revision'] == d.SOURCE, 'new panel drift')
    paired(a, b)
    # Exact shared pilot marginals and pair entries, including the old combined arm.
    pilot = main.pilot.pilot(old)[0]
    pilot.add(b, s)
    if exports is not None:
        check(main.check_exports.check_all(exports, extra) == 1, 'supplemental export')
    left, right = (w['performance']['logical_world_ticks'] for w in (r, s))
    return dict(usage=main.session.count(list(extra.values())), old_ticks=left, new_ticks=right,
                **solve(data['breakdown'], left - right))


def run():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', action='store_true')
    cli.add_argument('--exports', type=Path)
    args = cli.parse_args()
    result = report(args.exports)
    path = d.HERE / 'supplement.json'
    if args.record:
        with path.open('x') as out:
            out.write(json.dumps(result, indent=2, sort_keys=True) + '\n')
    check(v.read(path) == result, 'supplement drift')
    print(result['pilot']['ticks'], result['remainder']['ticks'],
          result['remainder']['joint_failure_ticks_bounds'], result['positive_lower'])


if __name__ == '__main__':
    run()
