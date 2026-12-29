"""Recover aggregate events and origin counts from verified historical receipts."""
from collections import Counter, defaultdict
from itertools import product, zip_longest

from ...living import native, reset, run as living
from .. import run as paired

check = paired.check
WINDOWS = ('initial', '1', 'gap', '2', 'both')
SIGNS = {'minus': (-1,), 'plus': (1,), 'both': (-1, 1)}
EVENT = ('stock', 'family', 'sign', 'window', 'stage', 'good', 'reset_action', 'switch_action')
EFFECT = ('stock', 'family', 'polarity', 'window', 'effect')
PRECHOICE = ('tick', 'uid', 'age', 'site', 'before', 'fee', 'health', 'cue', 'good', 'stock', 'features')
OUTCOME = ('destination', 'move', 'intake', 'after', 'remaining', 'alive', 'terrain')


def window(t, first, second):
    check(0 <= t < second+16 and 16 <= first <= second-16, 'schedule')
    if t < first:
        return 'initial'
    if t < first+16:
        return '1'
    return 'gap' if t < second else '2'


def events(left, right, first, second, expected):
    """Emit a single event per reached position, with reset action then intact action."""
    split = None
    for t, (x, y) in enumerate(zip_longest(left, right)):
        part = window(t, first, second)
        if x is None or y is None:
            check(split is not None, 'unequal lengths without a first disagreement')
            if x is None:
                yield part, 'reset_only', y['good'], y['action'], -1
            else:
                yield part, 'switch_only', x['good'], -1, x['action']
            continue
        check(all(x[k] == y[k] for k in ('tick', 'age', 'uid', 'cue', 'good')), 'different schedule')
        stage = 'later'
        if split is None:
            check(all(x[k] == y[k] for k in PRECHOICE), 'physical drift before first disagreement')
            if x['action'] == y['action']:
                check(all(x[k] == y[k] for k in OUTCOME), 'different consequence before first split')
                stage = 'prefix'
            else:
                check(t >= first, 'early divergence')
                split = t
                stage = 'boundary' if t in (first, second) else 'first'
        yield part, stage, x['good'], y['action'], x['action']
    check(split == expected, 'first disagreement time')


def verify(work, archives, selected, anchors):
    """Check all public aggregates. A full historical check also requires both replay builds."""
    if work is not None:
        check(work.is_dir() and not work.resolve().is_relative_to(native.e.REPO), 'external archives required')
        names = {str(r['seed'])+'.gz' for r in selected}
        for mode in ('main', 'alt'):
            check({p.name for p in (work/mode).glob('*.gz')} == names, 'incomplete replay archive')
        inputs = living.render(work, archives, anchors, True)
    else:
        files = ('main.sources', 'alt.sources', 'origins.csv', 'branches.csv', 'scent.csv', 'weights.csv')
        inputs = {k: (living.DATA/k).read_bytes() for k in files}
    _, outputs = living.verify(inputs, archives, anchors, True)
    for k, body in outputs.items():
        check(body == (living.DATA/k).read_bytes(), 'living receipt drift '+k)
    checks = reset.verify(work)
    check(checks == dict(pairs=1280, changes=157, uids=25, immediate=100, rest_gather=91),
          'first disagreement coverage')


def recover(work, selected, origins, copies):
    """Only anonymous transition counts and frequency tables leave this function."""
    people = {o['seed']: o for o in origins}
    transitions, effects = Counter(), defaultdict(Counter)
    for archive in selected:
        seed = archive['seed']
        origin = people[seed]
        uid = origin['uid']
        digest, raw = native.read(work/'main', archive)
        check(digest == origin['trace_sha256'], 'historical input drift')
        for stock, lines in raw.items():
            branches = reset.read_pair(lines)
            for sign in paired.SIGNS:
                left, right = [[native.e.unpack(r, origin['width']) for r in branches.get((sign, arm), [])]
                               for arm in (0, 4)]
                key = (seed, uid, stock, sign)
                target = copies[(*key, 'reset')]['arm_split']
                check(len(left) == copies[(*key, 'switch')]['ticks']
                      and len(right) == copies[(*key, 'reset')]['ticks'], 'exposure')
                counts = effects[stock, seed, sign]
                for event in events(left, right, origin['first'], origin['second'],
                                    None if target == '' else target):
                    transitions[stock, origin['family'], sign, *event] += 1
                    part, _, good, r, s = event
                    if min(r, s) >= 0:
                        counts[part] += int(s == 5*good)-int(r == 5*good)
                counts['both'] = counts['1']+counts['2']
    histogram = Counter()
    for stock, origin, label, part in product(paired.STOCKS, origins, SIGNS, WINDOWS):
        delta = sum(effects[stock, origin['seed'], sign][part] for sign in SIGNS[label])
        histogram[stock, origin['family'], label, part, delta] += 1
    return transitions, histogram
