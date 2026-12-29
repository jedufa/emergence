"""Audit the new evidence alone and against all earlier ERG prefixes."""
import argparse
from pathlib import Path
import sys

if __package__:
    from . import design as d
    from .. import check_exports
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from erg_memory.transfer import design as d
    from erg_memory import check_exports

v, t, check = d.v, d.t, d.check
ORDER = ('withdrawal', *d.ORDER)
WITHDRAWALS = ('WC', 'RC', 'WF', 'RF')


def joint(old, new, *, order=ORDER):
    check(not old.keys() & new.keys(), 'duplicate name')
    check(set(new) == set(order[:len(new)]) and len(new) <= len(order), 'unexpected panel')
    check(all(r['state'] == 'completed' for _, r in new.values()), 'incomplete new result')
    shared, engines, exports = {}, set(), set()
    for name, (plan, record) in {**old, **new}.items():
        engine = record['engine_sha256']
        engines.add(engine)
        if record['state'] == 'completed':
            check(record['export_sha256'] not in exports, 'duplicate export')
            exports.add(record['export_sha256'])
        for key, counts in v.check(plan, record).items():
            shared.setdefault((engine, key), []).append((plan['founders'], name, counts))
    check(len(engines) == 1, 'mixed engines')
    v.check_shared(shared)


def withdrawal(old, panel):
    plan, record = panel
    arms = ('LB', *WITHDRAWALS)
    check(tuple(v.check_plan(plan).values()) == tuple(t.RULES[k] for k in arms)
          and v.check_plan(plan)[plan['control_arm']] == t.RULES['LB'], 'wrong withdrawal arms')
    previous = t.recover(old)
    check(previous == v.read(d.HERE.parent/'lineage/expanded.json'), 'earlier totals')
    check(sum(previous['arms'][k] for k in arms) ==
          record['performance']['logical_world_ticks'], 'new logical total')
    c = t.a.Cohort(8192)
    for p, r in old.values():
        if p['founders'] == c.size and r['state'] == 'completed':
            c.add(p, r)
    check(c.alive[t.RULES['LB']] == c.pair(t.RULES['LB'], t.RULES['B'])['retained'] == 1
          and not any(c.alive[t.RULES[k]] for k in ('LC', 'LF')), 'substitution survival')
    check(all(c.intersection(t.RULES['LB'], t.RULES[k]) is None for k in WITHDRAWALS),
          'repeated pair')
    c.add(plan, record)
    return {k: c.pair(t.RULES['LB'], t.RULES[k])['retained'] for k in WITHDRAWALS}


def verify(private=None, complete=False):
    check(d.verify() == 312320, 'design rows')
    old, new = v.verify(), v.verify(d.HERE)
    joint(old, new)
    if complete:
        check(set(new) == set(ORDER), 'missing evidence')
    if private is not None:
        check(check_exports.check_all(private, new) == len(new), 'receipt count')
    result = withdrawal(old, new['withdrawal'])
    return old, new, result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--exports', type=Path)
    cli.add_argument('--complete', action='store_true')
    args = cli.parse_args()
    _, data, overlap = verify(args.exports, args.complete)
    print(len(data), 'new panels,', sum(r['rows']['committed_rows'] for _, r in data.values()),
          'rows, withdrawal intersections', overlap)
