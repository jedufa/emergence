"""Two anonymous tables with shared totals for every unmeasured intersection."""
from .. import bounds as h

b, e, t, check = h.b, h.e, h.t, h.check
ORDER = ('half_b', 'half_xb', 'half_c', 'half_xc')
ANCHORS = ('B', 'XB', 'C', 'XC')
MEASURED = (*range(11), *(11 + j for j, pair in enumerate(b.PAIRS)
                          if set(pair).intersection(ANCHORS)))
SHARED = tuple(i for i in range(56) if i not in MEASURED)
N = len(b.PATTERNS)
ZERO = (0,) * N
ROWS = (*(b.ROWS[j] + ZERO for j in MEASURED),
        *(ZERO + b.ROWS[j] for j in MEASURED),
        *(b.ROWS[j] * 2 for j in SHARED))
SIDES = ('left', 'right', 'combined')


def observed():
    """Only these four completed panels may enter the interim 5,120 evidence."""
    root = h.HERE
    old = e.v.verify()
    new = {name: tuple(e.v.read(root / section / (name + '.json'))
                       for section in ('plans', 'data')) for name in ORDER}
    e.joint(old, new, order=ORDER)
    cohort = t.a.Cohort(5120)
    for name, anchor, row in zip(ORDER, ANCHORS, e.d.PANELS[:4], strict=True):
        plan, record = new[name]
        arms = e.v.check_plan(plan)
        check(tuple(arms.values()) == tuple(t.RULES[x] for x in row.split()) and
              arms[plan['control_arm']] == t.RULES[anchor], 'unexpected arm or control')
        cohort.add(plan, record)
    check(len(cohort.shared) == 30, 'unexpected pair count')
    middle = [cohort.size, *(cohort.alive[c] for c in b.CONDITIONS)]
    for x, y in b.PAIRS:
        middle.append(cohort.intersection(t.RULES[x], t.RULES[y]))
    check(tuple(i for i, n in enumerate(middle) if n is not None) == MEASURED,
          'unexpected missing cells')
    start, stop = (h.blocks.collect(old, n) for n in (2048, 8192))
    before = b.observed(start[0])
    after = b.observed(stop[0])
    left = tuple(middle[i] - before[i] for i in MEASURED)
    right = tuple(after[i] - middle[i] for i in MEASURED)
    shared = tuple(after[i] - before[i] for i in SHARED)
    check(left[0] == right[0] == 3072 and min(*left, *right, *shared) >= 0,
          'invalid split')
    check(stop[0].alive[t.RULES['LB']] == stop[0].intersection(t.RULES['LB'], t.RULES['B'])
          == 1 and not any(stop[0].alive[t.RULES[x]] for x in ('LC', 'LF')),
          'unexpected substitution rescue')
    return left + right + shared, old, new, (start, cohort, stop)


def margins(inputs, side):
    j = len(MEASURED)
    x = inputs[:11]
    y = inputs[j:j+11]
    group = dict(left=x, right=y, combined=tuple(i + k for i, k in zip(x, y, strict=True)))
    return dict(zip(('size', *b.CODES), group[side], strict=True))


def objectives(inputs):
    out = {}
    for side in SIDES:
        counts = margins(inputs, side)
        row = dict(h.OBJECTIVES)
        for suffix in ('both', 'all'):
            pairs = zip(row['C_' + suffix], row['F_' + suffix], strict=True)
            row['rate_' + suffix] = tuple(counts['F']*c - counts['C']*f for c, f in pairs)
        for key, values in row.items():
            out[side + '.' + key] = ((ZERO if side == 'right' else values)
                                    + (ZERO if side == 'left' else values))
    return out


def duration(new, observations):
    """Secondary blank comparison. No substitution term occurs in these sums."""
    start, middle, stop = observations
    work = {k: (tuple(e.v.check_plan(p).values()), r['performance']['logical_world_ticks'])
            for k, (p, r) in new.items()}
    terms = [work[k][1] for k in ORDER]
    mid = {t.RULES[label]: x-y for label, x, y in
           zip(ANCHORS[:3], terms[:-1], terms[1:], strict=True)}
    check(t.q.reduce_system(work) == (mid, 4), 'unexpected logical work equations')
    t.q.development(middle, work, mid)
    blank, exchange = t.RULES['B'], t.RULES['XB']
    results = {}
    # Use only the shared ten structural arms when subtracting the first prefix.
    for side, lo, hi in [('left', start, (middle, mid)), ('right', (middle, mid), stop)]:
        cohort = t.a.Cohort(3072)
        cohort.entry = {i: hi[0].entry[i] - lo[0].entry[i] for i in range(3)}
        cohort.alive = {arm: hi[0].alive[arm] - lo[0].alive[arm] for arm in b.CONDITIONS}
        both = hi[0].intersection(blank, exchange) - lo[0].intersection(blank, exchange)
        ticks = {arm: hi[1][arm] - lo[1][arm] for arm in mid}
        t.q.development(cohort, {}, ticks)
        ordinary, changed = cohort.alive[blank], cohort.alive[exchange]
        contrast = t.q.duration.contrast(ticks[blank]-ticks[exchange], cohort.entry[0],
                                         ordinary, changed, (ordinary-both, changed-both), 3072)
        results[side] = dict(entrants=cohort.entry[0], ordinary_only=ordinary-both,
                             exchange_only=changed-both, ticks=contrast['ticks'],
                             common_failures=contrast['joint_failure_ticks_bounds'])
    return results
