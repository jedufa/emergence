"""Compare sign and normalized magnitude on the frozen CPU entry decisions."""

from collections import Counter
from hashlib import sha256
import json

from ..autopilot.lifetime.readout.probe import truncate
from . import threshold
from .threshold import GATHER, REST, STOCKS, check, native, needs


# (label, sign component, common score denominator). Peak per row stays 96.
METHODS = (('sign', 96, 1), ('mixed64', 64, 1), ('mixed32', 32, 1),
           ('magnitude', 0, 1), ('exact', 0, 1023))
STAGES = ('state_changed', 'scalar_changed', 'score_changed', 'winner_changed',
          'middle_switched', 'qualified', 'strict')
EXTRA = ('contrast_changed', 'binary_middle', 'binary_joint', 'anchors')
SIGN_FIELDS = ('state_changed', 'score_changed', 'offsets', 'actions', 'unique', 'anchors',
               'winner_changed', 'middle_switched', 'qualified', 'strict')


def _read(state, weights, sign_gain, denominator):
    # Exact magnitude multiplies the whole decision by 1023 before comparison.
    scalars = [denominator*sign_gain*native.sign(x)
               + truncate(denominator*(96-sign_gain)*x, 1023) for x in state]
    return scalars, [sum(x*w for x, w in zip(scalars, row, strict=True)) for row in weights]


def _replay(model, prefix, readings, lag, replacement):
    state = tuple(prefix)
    for i, value in enumerate(readings):
        state = model.step(state, replacement if i == len(readings)-lag else value, False)
    return state


def _histories(source):
    """Reconstruct magnitudes, which cannot be inferred from sign offsets."""
    raw = (needs.HERE/'data/entries.jsonl').read_bytes()
    check(sha256(raw).hexdigest() == threshold.PINS['needs/data/entries.jsonl'],
          'readout: entry drift')
    index = {subject['seed']: subject for subject in source['subjects']}
    paired = {(r['seed'], r['lag'], r['kind'], r['stock']): r
              for r in source['pairs'] if r['loop'] == 'native'}
    check(len(index) == 126 and len(paired) == source['native']['pairs'] == 13860,
          'readout: panel coverage')
    for archive, line in zip(needs.n.assignments()[1], raw.splitlines(), strict=True):
        record = json.loads(line)
        seed, person = record['seed'], record['person']
        check(seed == archive['seed'], 'readout: assignment')
        if person is None:
            continue
        subject = index.pop(seed)
        model = native.Model(archive['capture'])
        _, _, prefix, prior, _, _ = native.p.decode(archive['capture'])
        readings = prior + person['bridge']
        check(model.uid == person['uid'] == subject['uid'] and len(readings) == 11
              and model.gain == 96 and all(w % 96 == 0 for row in model.motor for w in row),
              'readout: controller identity')
        weights = [[w//96 for w in row] for row in model.motor]
        for lag in range(1, 12):
            x = readings[-lag]
            for kind, low, high in (('wide', 16, 128), ('local', max(1, x-1), x+1)):
                states = [_replay(model, prefix, readings, lag, y) for y in (low, high)]
                rows = [paired.pop((seed, lag, kind, stock)) for stock in STOCKS]
                check(all((r['low'], r['high'], r['uid']) == (low, high, model.uid)
                          for r in rows), 'readout: history pairing')
                yield rows, subject['bases'], states, weights
    check(not index and not paired, 'readout: unconsumed rows')


def _decision(base, states, reads, denominator):
    if denominator != 1:
        base = [[score*denominator for score in row] for row in base]
    (a, lo), (b, hi) = reads
    left, right = threshold._choices(base, lo), threshold._choices(base, hi)
    # Auxiliary inequalities identify where competitors displace a necessary
    # rest or gather win. They never substitute for the seven-action result.
    margins = [[row[GATHER]-row[REST]+offset[GATHER]-offset[REST] for row in base]
               for offset in (lo, hi)]
    split = (margins[0][1] > 0) != (margins[1][1] > 0)
    held = all((x > 0) != (z > 0) for x, _, z in margins)
    return dict(state_changed=states[0] != states[1], scalar_changed=a != b,
                score_changed=lo != hi, offsets=[lo, hi], actions=[left[0], right[0]],
                contrast_changed=margins[0] != margins[1], contrast_numerators=margins,
                binary_middle=split, binary_joint=split and held,
                unique=[left[1], right[1]], **threshold._classify(left, right))


def _record(bucket, row, observed, sign, states, base):
    check(not observed['qualified'] or observed['binary_joint'], 'readout: impossible joint result')
    check(all(observed[a] or not observed[b] for a, b in zip(STAGES, STAGES[1:])),
          'readout: decision without its prerequisite')
    counts = bucket['by_seed'].setdefault(row['seed'], Counter())
    counts['pairs'] += 1
    for key, changes in bucket['transitions'].items():
        counts[key] += observed[key]
        if observed[key]:
            changes['retained' if sign[key] else 'gained'] += 1
        else:
            changes['lost' if sign[key] else 'neither'] += 1
    counts['local_qualified'] += observed['qualified'] and row['kind'] == 'local'
    counts['different_from_sign'] += observed['actions'] != sign['actions']
    if observed['middle_switched'] or observed['binary_joint']:
        case = {k: row[k] for k in ('seed', 'uid', 'stock', 'kind', 'lag', 'low', 'high')}
        bucket['cases'].append(dict(**case, states=[list(s) for s in states], bases=base,
                                    sign=sign, intervention=observed))


def _summarize(name, gain, denominator, bucket):
    by_seed = bucket['by_seed']
    totals = Counter()
    for counts in by_seed.values():
        totals.update(counts)
    check(len(by_seed) == 126 and all(c['pairs'] == 110 for c in by_seed.values()),
          'readout: incomplete coverage')
    drops = {b: totals[a]-totals[b] for a, b in zip(STAGES, STAGES[1:])}
    return dict(method=name, sign_gain=gain, magnitude_gain=96-gain, denominator=denominator,
                counts=dict(totals), sequential_losses=drops,
                subjects={key: sum(c[key] > 0 for c in by_seed.values()) for key in totals},
                transitions=bucket['transitions'],
                per_origin=[dict(seed=seed, **c) for seed, c in by_seed.items()],
                cases=bucket['cases'])


def analyze(source):
    """Use a trusted in-memory threshold.build(include_pairs=True) result."""
    observations = {name: dict(by_seed={}, cases=[], transitions={
        key: dict(gained=0, lost=0, retained=0, neither=0) for key in STAGES+EXTRA})
        for name, _, _ in METHODS}
    for rows, bases, states, weights in _histories(source):
        readings = {name: [_read(h, weights, gain, d) for h in states]
                    for name, gain, d in METHODS}
        for row in rows:
            base = bases[row['stock']]
            sign = _decision(base, states, readings['sign'], 1)
            check(all(row[k] == sign[k] for k in SIGN_FIELDS), 'readout: sign replay differs')
            for name, _, denominator in METHODS:
                decision = sign if name == 'sign' else _decision(base, states, readings[name], denominator)
                _record(observations[name], row, decision, sign, states, base)
    return dict(schema='eimf.readout.v1', route=source['route'], population=source['population'],
                scope='detached CPU readout sensitivity on the intact threshold histories',
                source_pairs_sha256=source['pairs_sha256'], source_sha256=source['source_sha256'],
                stages=list(STAGES), pairs=source['native']['pairs'],
                methods=[_summarize(n, g, d, observations[n]) for n, g, d in METHODS],
                limitations=['The histories are artificial and may be unreachable.',
                             'Repeated comparisons share subjects and contexts.',
                             'No reward, cost, physical trajectory or learning was measured.'])


def build():
    return analyze(threshold.build(include_pairs=True))


def markdown(result):
    lines = [
        '## Does reading private magnitude change the decision?',
        '',
        f"Each method scores all {result['pairs']:,} history pairs with seven competing actions. "
        "A joint case requires a rest and gather exchange at the middle with both anchors intact.",
        '',
        '| Method | State | Row scalar | Score | Winner | Middle | Joint | Strict |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for m in result['methods']:
        cells = [f"{m['counts'][key]:,}" for key in result['stages']]
        lines.append('| ' + ' | '.join([m['method'], *cells]) + ' |')
    m = next(m for m in result['methods'] if m['method'] == 'magnitude')
    wins = m['transitions']['winner_changed']
    scores = m['transitions']['score_changed']
    lines += ['', 'Mixed settings allocate 64 or 32 of 96 units to sign and the remainder '
              'to normalized magnitude. Exact magnitude omits per-row truncation.',
              '', f"Compared with sign, truncated magnitude gained {scores['gained']} score "
              f"differences and lost {scores['lost']}. It gained {wins['gained']} winner "
              f"differences and lost {wins['lost']}.",
              '', ' '.join(result['limitations'])]
    return '\n'.join(lines)
