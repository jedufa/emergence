"""Reconstruct duration contrasts on one historical GPU schedule. No dispatch."""
import argparse
import json
from pathlib import Path

from .. import study as s
from ..parts import study as parts
from ..withdrawal import report as withdrawal

HERE = Path(__file__).resolve().parent
v, check, k = s.v, s.check, s.keys
INNER = (678, 716, 754)
PAIRS = {'fr': ('F', 'RF'), 'fl': ('F', 'LF'), 'rl': ('RF', 'LF')}
DESIGN = {'p640br': (640, 'B', 'RF'),
          **{f'p{n}{tag}': (n, *arms) for n in INNER for tag, arms in PAIRS.items()}}
CONTROLS = {'B': 'blank', 'F': 'fresh', 'RF': 'rowthree'}
TESTS = ('F_minus_LF', 'RF_minus_LF')


def verify(data, anchor_only):
    expected = {'p640br'} if anchor_only else set(DESIGN)
    check(set(data) == expected, 'missing or unexpected panel')
    for name, (plan, rec) in data.items():
        n, left, right = DESIGN[name]
        check(rec['source_revision'] == (v.D2_SHARED if n == 754 else v.PIPELINE) and plan['founders'] == n
              and plan['analysis_id'] == 'duet.matched_survival.v1'
              and plan['question_id'] == 'd2-resolve-'+name
              and plan['fields_per_founder'] == 1 and plan['control_arm'] == CONTROLS[left]
              and tuple(v.check_plan(plan).items()) == ((CONTROLS[left], k[left]), (name, k[right])),
              'wrong panel design or source')


def triangle(fr, fl, rl):
    """Solve (F+RF, F+LF, RF+LF) with no assumption about physical work."""
    twice = fr + fl - rl
    check(twice % 2 == 0, 'noninteger triangle')
    f = twice // 2
    totals = {'F': f, 'RF': fr - f, 'LF': fl - f}
    check(min(totals.values()) >= 0, 'negative logical work')
    return totals


def point(c, z):
    # At 640 only sums B+F, B+RF, B+LF are identified. B cancels below.
    # At all subsequent cuts these are absolute cumulative logical ticks.
    check([c.alive[k[a]] for a in ('F', 'RF', 'LF')] == [8, 7, 0],
          'unexpected survivor within the selected interval')
    if c.size != 640:
        check(c.intersection(k['F'], k['RF']) == 7, 'RF survivors outside F')
    return dict(last=c.size, entered=c.entry[2], F_minus_LF=z['F']-z['LF'],
                RF_minus_LF=z['RF']-z['LF'], RF_minus_F=z['RF']-z['F'])


def logical(pair):
    return pair[1]['performance']['logical_world_ticks']


def anchor(prior, data):
    c = s.t.a.Cohort(640)
    z = {}
    for arm, pair in [('F', prior['part640_intact']), ('LF', prior['part640_replace']),
                      ('RF', data['p640br'])]:
        c.add(*pair)
        z[arm] = logical(pair)
    check(parts.prefix(prior, 640) == (640, 130, 8, 120676), 'earlier anchor drift')
    return point(c, z), z, c


def shift_range(n, entered, z, saved):
    """Possible shared additive offsets to logical totals with one development."""
    # For arm a, z[a]+offset equals D + its challenge ticks. Thus offset-D
    # lies in the intersection of the shifted challenge ranges.
    low = max(entered+saved[a]*s.CAP-t for a, t in z.items())
    high = entered*v.CHALLENGE-max(z.values())
    check(low <= high, 'inconsistent challenge ranges')
    return low+entered*v.PREFIX+n-entered, high+n*v.PREFIX


def check_work(c, base, ends):
    """Cross-check even the absolute work between cuts against entry and survival."""
    # In the three matched sums at 640 the common blank work appears once.
    # Subtract it there and add it back in the first disjoint interval.
    low, high = shift_range(c.size, c.entry[0], {'B': 0}, {'B': c.alive[k['B']]})
    a, b = shift_range(c.size, c.entry[2], base, {arm: c.alive[k[arm]] for arm in base})
    low, high = max(low, -b), min(high, -a)
    for i, (block, end) in enumerate(ends):
        diff = {arm: end[arm]-base[arm] for arm in base}
        a, b = shift_range(block['assigned'], block['entered'], diff, dict.fromkeys(diff, 0))
        if i == 0:
            check(max(low, a) <= min(high, b), 'inconsistent blank work')
        else:
            check(a <= 0 <= b, 'impossible disjoint work')
        base = end


def interior(n, data):
    c = s.t.a.Cohort(n)
    work = {}
    for tag in PAIRS:
        p, r = data[f'p{n}{tag}']
        c.add(p, r)
        work[tag] = tuple(v.check_plan(p).values()), logical((p, r))
    z = triangle(*(work[tag][1] for tag in ('fr', 'fl', 'rl')))
    solved, rank = s.t.q.reduce_system(work)
    check(rank == 3 and solved == {k[a]: t for a, t in z.items()}, 'inconsistent triangle')
    return point(c, z), z


def interval(lo, hi):
    n = hi['last'] - lo['last']
    entered = hi['entered'] - lo['entered']
    check(n > 0 and 0 <= entered <= n, 'non-nested entry')
    out = dict(first=lo['last']+1, last=hi['last'], assigned=n, entered=entered,
               early=n-entered, triple_failures=entered)
    for key in (*TESTS, 'RF_minus_F'):
        out[key] = hi[key] - lo[key]
        check(abs(out[key]) <= s.CAP*entered, 'impossible duration contrast')
    check(out['RF_minus_F'] == out['RF_minus_LF']-out['F_minus_LF'], 'contrast identity')
    return out


def score(blocks):
    check(len(blocks) == 4 and all(b['assigned'] == 38 for b in blocks), 'wrong partition')
    counts = {key: sum(b[key] > 0 for b in blocks) for key in TESTS}
    return {key: dict(positive_groups=n, passes=n >= 3) for key, n in counts.items()}


def bounds(entered, same, ordinary, change):
    """Ordinary and withdrawal share all winners. Lag substitution saves none."""
    failures = entered - same
    cap = failures*s.CAP
    # On a triple failure both contrasts against substitution lie in ±14,399.
    # The same unknown survivor contribution offsets both observed totals.
    low = max(0, ordinary-cap, ordinary+change-cap)
    high = min(same*s.CAP, ordinary+cap, ordinary+change+cap)
    check(0 <= same <= entered and low <= high and abs(change) <= cap, 'infeasible bounds')
    return dict(entered=entered, shared_survivors=same, triple_failures=failures,
                withdrawal_minus_ordinary=change,
                ordinary_minus_substitution=[ordinary-high, ordinary-low],
                withdrawal_minus_substitution=[ordinary+change-high, ordinary+change-low])


def retrospective(cuts, group):
    first, second = cuts[:2]
    saved = v.read(withdrawal.HERE/'results.json')['cells']
    result = {}
    for mode, arm in (('F', 'R'), ('C', 'W')):
        q = withdrawal.interval(second, first, mode, arm)
        check(q == saved[arm+mode]['793-1024'] and q['ordinary_only'] == q['removal_only'] == 0,
              'survivor sets differ')
        check(second[0].alive[k['L'+mode]] == 0, 'substitution survivors')
        result[arm+mode] = bounds(q['entered'], q['both'], q['reading_cost'], q['removal_ticks'])
        if mode == 'F':
            result['pooled_RF'] = bounds(q['entered']+group['entered'], q['both'],
                                         q['reading_cost']+group['F_minus_LF'],
                                         q['removal_ticks']+group['RF_minus_F'])
    return result


def report(exports=None, anchor_only=False):
    # withdrawal.load calls s.verify() and reconstructs the 792 and 1024 cuts.
    cuts, earlier = withdrawal.load(None)
    prior = v.verify(parts.d.HERE)
    check(all(prior[name][0] == plan for name, plan in parts.d.plans().items()), 'parts design')
    data = v.verify(HERE)
    if anchor_only:
        data = {a: pair for a, pair in data.items() if a == 'p640br'}
    verify(data, anchor_only)
    s.previous.joint({**v.verify(), **prior, **earlier}, data, order=tuple(DESIGN))
    if exports is not None:
        check(s.check_exports.check_all(exports, data) == len(data), 'export count')
    c, z = cuts[0]
    start, base, anchor_cohort = anchor(prior, data)
    end = {a: z[k[a]] for a in ('F', 'RF', 'LF')}
    finish = point(c, end)
    group = interval(start, finish)
    check((group['entered'], group['F_minus_LF']) == (29, 7051), 'earlier segment drift')
    check_work(anchor_cohort, base, [(group, end)])
    out = dict(group=group, retrospective=retrospective(cuts, group),
               usage=s.session.count(list(data.values())))
    if not anchor_only:
        middle, totals = zip(*(interior(n, data) for n in INNER))
        points = [start, *middle, finish]
        blocks = [interval(a, b) for a, b in zip(points, points[1:])]
        check_work(anchor_cohort, base, zip(blocks, (*totals, end), strict=True))
        for key in ('assigned', 'entered', 'early', *TESTS, 'RF_minus_F'):
            check(sum(r[key] for r in blocks) == group[key], 'disjoint reassembly')
        out.update(blocks=blocks, tests=score(blocks), totals=dict(zip(map(str, INNER), totals)))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--exports', type=Path)
    cli.add_argument('--anchor-only', action='store_true')
    args = cli.parse_args()
    print(json.dumps(report(args.exports, args.anchor_only), indent=2, sort_keys=True))
