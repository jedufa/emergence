"""Exploratory one-factor motor interventions on the archived threshold grid."""

from collections import Counter

from . import threshold
from .threshold import CUES, GATHER, REST, check


GAIN = 96
SEVEN = tuple(range(7))
BINARY = (REST, GATHER)


def _intervene(bases, offset, gain, contrast, actions, scale):
    """Scale all private terms or shift the two task scent coefficients symmetrically."""
    bias = [gain * (x // GAIN) for x in offset]
    winners, margins = [], []
    for cue, base in zip(CUES, bases, strict=True):
        scores = [mid + scale*(b-mid) + x
                  for mid, b, x in zip(bases[1], base, bias, strict=True)]
        scores[GATHER] += contrast * cue
        scores[REST] -= contrast * cue
        winner = max(actions, key=scores.__getitem__)
        winners.append(winner)
        margins.append(scores[winner] - max(scores[k] for k in actions if k != winner))
    return winners, margins


def _evaluate(bases, row, gain, contrast, actions, scale=1):
    a, b = [_intervene(bases, o, gain, contrast, actions, scale) for o in row['offsets']]
    status = threshold._classify((a[0], min(a[1]) > 0), (b[0], min(b[1]) > 0))
    return dict(actions=[a[0], b[0]], margins=[a[1], b[1]], qualified=status['qualified'],
                strict=status['strict'])


def _grid():
    yield 'native', GAIN, 0, SEVEN, 1
    yield 'binary', GAIN, 0, BINARY, 1
    for gain in range(193):
        if gain != GAIN:
            yield 'gain', gain, 0, SEVEN, 1
    for scale in range(17):
        if scale != 1:
            yield 'scale', GAIN, 0, SEVEN, scale
    for delta in range(-16, 17):
        if delta:
            yield 'contrast', GAIN, delta, SEVEN, 1


def _can_split(bases, offsets, gain):
    # A middle rest/gather split requires different signs of gather-minus-rest,
    # with zero on the rest side. Neither anchor nor other actions can repair it.
    center = bases[1][GATHER] - bases[1][REST]
    lo, hi = [center + gain * ((o[GATHER] - o[REST]) // GAIN) for o in offsets]
    return (lo > 0) != (hi > 0)


def _summarize(candidates, method, gain, contrast, actions, scale):
    counts = Counter(qualified=0, strict=0, gained=0, lost=0, local=0, low_rest=0)
    subjects, strict_subjects = set(), set()
    witness = None
    for bases, row in candidates:
        if _can_split(bases, row['offsets'], gain):
            after = _evaluate(bases, row, gain, contrast, actions, scale)
        else:
            after = None
        if not after or not after['qualified']:
            counts['lost'] += row['qualified']
            continue
        subjects.add(row['seed'])
        if after['strict']:
            strict_subjects.add(row['seed'])
        counts.update(qualified=1, strict=int(after['strict']), gained=int(not row['qualified']),
                      local=int(row['kind'] == 'local'), low_rest=int(after['actions'][0][0] == REST))
        if not row['qualified'] and witness is None:
            restored = _evaluate(bases, row, GAIN, 0, SEVEN)
            check(restored['actions'] == row['actions'] and not restored['qualified'],
                  'compensation: restored comparison differs')
            witness = {k: row[k] for k in ('seed', 'uid', 'stock', 'kind', 'lag', 'low', 'high')}
            witness.update(restored=restored, intervention=after)
    record = dict(method=method, gain=gain, contrast=contrast, scale=scale, actions=len(actions),
                  subjects=len(subjects), origins=sorted(subjects),
                  strict_subjects=len(strict_subjects), **counts)
    return record, witness


def build():
    """No actor selection or feedback. Apply each setting globally on the same recorded inputs."""
    return analyze(threshold.build(include_pairs=True))


def analyze(source):
    """Reduce a trusted, in-memory threshold.build(include_pairs=True) result."""
    bases = {r['seed']: r['bases'] for r in source['subjects']}
    rows = [r for r in source['pairs'] if r['loop'] == 'native']
    grid, examples = [], {}
    candidates = []
    for row in rows:
        base = bases[row['seed']][row['stock']]
        check(all(value % GAIN == 0 for offset in row['offsets'] for value in offset),
              'compensation: nonintegral private contribution')
        intact = _evaluate(base, row, GAIN, 0, SEVEN)
        check(intact['actions'] == row['actions']
              and [min(m) > 0 for m in intact['margins']] == row['unique']
              and intact['qualified'] == row['qualified'] and intact['strict'] == row['strict'],
              'compensation: first-choice replay differs')
        # A constant private contrast across histories rules out every
        # intervention below. Retain all such pairs in each denominator.
        a, b = row['offsets']
        if a[GATHER] - a[REST] != b[GATHER] - b[REST]:
            candidates.append((base, row))
        else:
            check(not row['qualified'], 'compensation: constant contrast split')
    for method, gain, contrast, actions, scale in _grid():
        result, witness = _summarize(candidates, method, gain, contrast, actions, scale)
        grid.append(result)
        if witness:
            key = abs(gain - GAIN) + abs(contrast) + abs(scale - 1)
            # Report both settings equally close to baseline when tied.
            examples.setdefault(method, {}).setdefault(key, []).append(dict(setting=result, case=witness))
    check(grid[0]['qualified'] == source['native']['qualified']
          and grid[0]['strict'] == source['native']['strict']
          and grid[0]['subjects'] == source['native']['qualifying_subjects'],
          'compensation: baseline does not reproduce intact panel')
    return dict(schema='eimf.compensation.v1', route=source['route'],
                scope='exploratory motor substitutions at a frozen choice',
                population=source['population'], pairs=len(rows), variable_contrast_pairs=len(candidates),
                source_pairs_sha256=source['pairs_sha256'], grid=grid,
                nearest_gains={method: values[min(values)] for method, values in examples.items()},
                limitations=['The search reuses historical individuals. No transferable optimum is estimated.',
                             'Private histories can be physically impossible. Changes are imposed at scoring only.',
                             'No evolutionary, economic, learning or retention result follows.'])


def markdown(result):
    lines = [
        '## Can a scoring intervention remove the immediate obstacle?',
        '',
        f"Of {result['pairs']:,} matched pairs, {result['variable_contrast_pairs']:,} changed the "
        "private gather-minus-rest contrast. Each setting uses the full panel.",
        '',
        '| Diagnostic | Settings | Nearest setting gaining a pair | Pairs meeting both | Strict | Subjects |',
        '|---|---:|---|---:|---:|---:|',
    ]
    for method, label in (('native', 'Intact'), ('binary', 'Rest and gather only'),
                          ('gain', 'Private gain'), ('scale', 'All scent coefficients × factor'),
                          ('contrast', 'Symmetric scent shift')):
        settings = [r for r in result['grid'] if r['method'] == method]
        selected = [r['setting'] for r in result['nearest_gains'].get(method, [])]
        if method in ('native', 'binary'):
            selected = settings
        if not selected:
            lines.append(f'| {label} | {len(settings)} | none | — | — | — |')
        for r in selected:
            setting = r[method] if method in ('gain', 'scale', 'contrast') else 'fixed'
            lines.append(f"| {label} | {len(settings)} | {setting} | {r['qualified']} | "
                         f"{r['strict']} | {r['subjects']} |")
    lines += ['', 'The symmetric shift adds the stated amount to gather’s scent weight and subtracts it '
              'from rest’s. Either anchor orientation is allowed. All other policy weights are fixed.',
              '', ' '.join(result['limitations'])]
    return '\n'.join(lines)
