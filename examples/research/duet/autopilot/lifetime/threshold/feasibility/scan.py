"""Finite two-dimensional search on the matched post-harvest body."""
from collections import Counter
from functools import lru_cache
from itertools import product

from .native import check, e, t

LENGTHS = (2, 4, 6, 8)
DIRECTIONS = ('aligned', 'inverse')
TARGETS = ('scent', 'stock', 'menu', 'single')
LO, HI = -16, 127


def orders(n):
    # Relabel sides so that A always ends in a loss.
    for prefix in product((0, 1), repeat=n-1):
        if 2*sum(prefix) == n:
            yield prefix+(0,)


def features(tape, tick, energy, stock, scent):
    """Food at observation replaces both stock-bearing channels."""
    d = tape[tick]
    f = d['features'].copy()
    f[1] = e.clip(energy//8-16)
    f[3] = stock//4-16
    f[8] = scent
    f[15] = e.clip(f[15]-d['stock']+stock)
    return f


def bit_min(mask):
    return (mask & -mask).bit_length()-1


def winners(intercepts, slopes, k, gap):
    """A 144-bit scent mask from six simultaneous affine inequalities."""
    lo, hi = LO, HI
    for j in range(7):
        if j == k:
            continue
        a = slopes[k]-slopes[j]
        b = intercepts[k]-intercepts[j]-gap
        if a > 0:
            lo = max(lo, -(b//a))
        elif a < 0:
            hi = min(hi, b//(-a))
        elif b < 0:
            return 0
        if lo > hi:
            return 0
    return ((1 << (hi-lo+1))-1) << (lo-LO)


def interior(rows):
    safe = [0]*len(rows)
    for i in range(1, len(rows)-1):
        common = rows[i-1] & rows[i] & rows[i+1]
        safe[i] = common & (common >> 1) & (common << 1)
    return safe


def first_line(r, m, g):
    """Lexicographic (rest, middle, gather), either orientation."""
    if not (r and m and g):
        return None
    # For each possible rest, keep only middles which have a gather beyond.
    below = m & ~((1 << (bit_min(g)+1))-1)
    above = m & ((1 << (g.bit_length()-1))-1)
    while r:
        j = bit_min(r)
        possible = (below & ((1 << j)-1)) | (above >> (j+1) << (j+1))
        if possible:
            k = bit_min(possible)
            return j, k, bit_min(g) if k < j else bit_min(g >> (k+1)) + k+1
        r &= r-1
    return None


def first_point(rows):
    return next(([7+j, LO+bit_min(x)] for j, x in enumerate(rows) if x), None)


def witnesses(rest, middle, gather):
    """Each field maps a stock row to the 144 possible scent bits."""
    point = first_point(middle)
    if point is None:
        return {}
    out = {'single': [point]}
    r, g = first_point(rest), first_point(gather)
    if not r or not g:
        return out
    out['menu'] = [r, point, g]
    for j, column in enumerate(zip(rest, middle, gather, strict=True)):
        line = first_line(*column)
        if line:
            out['scent'] = [[7+j, LO+k] for k in line]
            break
    for x in range(HI-LO+1):
        if not any((v >> x) & 1 for v in middle):
            continue
        line = first_line(*(sum(((v >> x) & 1) << i for i, v in enumerate(rows))
                            for rows in (rest, middle, gather)))
        if line:
            out['stock'] = [[7+j, LO+x] for j in line]
            break
    return out


def private(h, genes):
    return tuple(96*sum(e.sign(value)*genes[j*(j+9)+2+k] for j, value in enumerate(h))
                 for k in range(7))


def one(item, cap, tape, *, repeated=False):
    person = item['person']
    _, _, _, genes, _, _ = t.o.s.resolution(cap, person['policy'])
    policy = person['policy']
    slope = policy[8::16]

    @lru_cache(None)
    def grid(tick):
        n = tape[tick]['stock']
        bases = []
        for value in range(7, n+1):
            # Zero the energy bin as well as scent.
            f = features(tape, tick, 128, value, 0)
            bases.append(t.o.s.source.dot(policy, f, [0]*7))
        return bases

    def shift(energy, h):
        return tuple(v+e.clip(energy//8-16)*w
                     for v, w in zip(private(h, genes), policy[1::16], strict=True))

    def row(base, offset):
        return [v+a for v, a in zip(base, offset, strict=True)]

    @lru_cache(None)
    def acquisition(tick, left, right):
        for j, base in enumerate(grid(tick)):
            m = winners(row(base, left), slope, 5, 1)
            if m:
                m &= winners(row(base, right), slope, 5, 1)
            if m:
                return [7+j, LO+bit_min(m)]
        return None

    @lru_cache(None)
    def query(tick, left, right):
        # If both relative advantages agree no single R/G switch can occur.
        contrast = (right[5]-right[0]) - (left[5]-left[0])
        if not contrast:
            return {}
        direction = 'aligned' if contrast > 0 else 'inverse'
        rest, gather = (left, right) if contrast > 0 else (right, left)
        results = {}
        for gap, kind in ((1, 'strict'), (4, 'robust')):
            both_r, middle, both_g = [], [], []
            for base in grid(tick):
                a, b = row(base, rest), row(base, gather)
                ra, gb = winners(a, slope, 0, gap), winners(b, slope, 5, gap)
                both_r.append(ra & winners(b, slope, 0, gap))
                both_g.append(gb & winners(a, slope, 5, gap))
                middle.append(ra & gb)
            fields = (both_r, middle, both_g)
            found = witnesses(*(map(interior, fields) if kind == 'robust' else fields))
            for name, points in found.items():
                results[f'{kind}/{direction}/{name}'] = points
        return results

    def common_food(order):
        # Post hoc repeated-offer restriction. Prefix states are invariant
        # under choice of common training offer once full gathers win.
        masks = [(1 << (HI-LO+1))-1]*(min(v['stock'] for v in tape[:len(order)])-6)
        for k in range(len(order)):
            _, a, b, _ = walk(order[:k])
            left, right = shift(*a), shift(*b)
            for i, mask in enumerate(masks):
                if mask:
                    base = grid(k)[i]
                    masks[i] &= (winners(row(base, left), slope, 5, 1)
                                 & winners(row(base, right), slope, 5, 1))
            if not any(masks):
                return None
        return first_point(masks)

    def update(state, good, tick):
        energy, h = state
        balance = energy-1-tape[tick]['fee']+(7 if good else -7)
        if balance <= 0:
            return None
        return balance, tuple(e.next_hidden(genes, h, balance))

    @lru_cache(None)
    def walk(order):
        if not order:
            initial = person['energy'], tuple(person['hidden'])
            return 'acquired', initial, initial, []
        k = len(order)-1
        status, a, b, path = walk(order[:-1])
        if status != 'acquired':
            return status, None, None, []
        food = acquisition(k, shift(*a), shift(*b))
        if food is None:
            return 'no_common_gather', None, None, []
        a, b = update(a, order[-1], k), update(b, not order[-1], k)
        if not a or not b:
            return 'death', None, None, []
        return 'acquired', a, b, path+[food]

    groups = []
    for n in LENGTHS:
        totals, first = Counter(), {}
        for order in orders(n):
            status, a, b, food = walk(order)
            totals['orders'] += 1
            totals[status] += 1
            if status != 'acquired':
                continue
            check(a[0] == b[0] and a[0] > 0, 'unmatched energy')
            offsets = shift(*a), shift(*b)
            totals['private_difference'] += int(offsets[0] != offsets[1])
            outcomes = query(n, *offsets)
            if repeated:
                outcomes = {k: v for k, v in outcomes.items() if k.startswith('robust/')}
                if not outcomes:
                    continue
                totals['prior_robust'] += 1
                same = common_food(order)
                if not same:
                    continue
                totals['shared_feeder'] += 1
                food = [same]*n
            for label, points in outcomes.items():
                totals[label] += 1
                if label not in first:
                    first[label] = dict(order=''.join(map(str, order)), food=food,
                                        points=points, final=a[0])
        groups.append(dict(length=n, totals=dict(totals), first=first))
    for fn in (walk, acquisition, query, grid):
        fn.cache_clear()
    return dict(seed=item['seed'], uid=person['uid'], groups=groups)


def summary(records, *, repeated=False):
    def counts(rows):
        totals = Counter()
        for row in rows:
            available = [k for k, v in row.items() if v]
            totals.update(available)
            for level in (('robust',) if repeated else ('strict', 'robust')):
                for target in TARGETS:
                    totals[f'{level}/either/{target}'] += any(
                        f'{level}/{d}/{target}' in available for d in DIRECTIONS)
        return dict(totals)

    per_length = {}
    groups = [v['groups'] for v in records]
    for j, n in enumerate(LENGTHS):
        rows = [r[j]['totals'] for r in groups]
        total = sum((Counter(r) for r in rows), Counter())
        check(total['orders'] == total['acquired'] + total['death'] + total['no_common_gather'],
              'acquisition accounting')
        per_length[str(n)] = dict(pairs=dict(total), uids=counts(rows))
    any_length = counts([sum((Counter(r['totals']) for r in group), Counter()) for group in groups])
    check(len(records) == len({r['seed'] for r in records}) == 126, 'assignment coverage')
    return dict(assigned=512, prior_lost=384, entry_loss=2, exposed=126,
                by_length=per_length, uids=any_length)
