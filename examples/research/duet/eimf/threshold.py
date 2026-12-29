"""CPU W32 threshold capacity on the sealed needs panel, with no simulation."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json

from ..autopilot.lifetime.needs import run as needs
from ..autopilot.lifetime.reversal import native


check, emit = needs.check, needs.e.emit
STOCKS = needs.n.STOCKS
CUES = (-16, 0, 16)
REST, GATHER = 0, 5
PINS = {
    'needs/THRESHOLD_PLAN.md': '31806f4b0ad3058a86c194c51ea6b02a408bf2295b928d917771a91f83b8b78d',
    'needs/data/entries.jsonl': 'd9e419449e257001c236e4d953307414756244e757eeb3be2de40529ed0e1b0f',
    'needs/data/history.json': '88fd0c087e7e4585f022c440c01c224bd589469fd4d0f7d16d94273946c28607',
    'living/data/origins.csv': '216c686f8f0caecc936ead90c4b53a9511233c9bb0de66ee2309eba283458f26',
}


def _choices(bases, offset):
    """Three separate choices made from the same frozen private state."""
    scores = [[b + x for b, x in zip(row, offset, strict=True)] for row in bases]
    return [native.winner(row) for row in scores], all(row.count(max(row)) == 1 for row in scores)


def _classify(left, right):
    a, b = left[0], right[0]
    binary = {REST, GATHER}
    both = set(a[::2]) == set(b[::2]) == binary
    check(not both or a[::2] == b[::2], 'threshold: impossible anchor reversal')
    switched = {a[1], b[1]} == binary
    qualified = both and switched
    return dict(winner_changed=a != b, anchors=both, middle_switched=switched,
                qualified=qualified, strict=qualified and left[1] and right[1])


def _controls():
    # One row, input +1, self-link -1. Only the gather score sees its sign.
    genes = [1] + [0] * 8 + [-1]
    bases = [[0, -32, -32, -32, -32, 7*x, -32] for x in CUES]
    histories = []
    for first in (10, 90):
        state = needs.e.next_hidden(genes, [0], first)
        final = needs.e.next_hidden(genes, state, 50)
        histories.append(_choices(bases, [0]*5 + [96*native.sign(final[0]), 0]))
    fixed = _choices(bases, [0]*5 + [4, 0])
    check(_classify(*histories)['strict'] and not _classify(fixed, fixed)['qualified'],
          'threshold: constructed readout controls failed')
    return dict(negative_self_link=[row[0] for row in histories], fixed_threshold=fixed[0])


def _context(record, memory):
    bases = {}
    p = record['person']
    for stock in STOCKS:
        row = record['first'][stock]
        f = row['features'].copy()
        # Native policy compensates upkeep at decision time.
        f[1] = needs.e.clip(p['energy']//8-16)
        check(needs.dot(p['policy'], f, memory) == row['scores'], 'threshold: factual scores')
        bases[stock] = []
        for cue in CUES:
            f[8] = cue
            bases[stock].append(needs.dot(p['policy'], f, [0]*7))
    return bases


def _capacity(model, bases, slope, prefix):
    """Successive necessary conditions, from score spacing to competing actions."""
    driven = []
    for i, links in enumerate(model.links):
        driven.append(bool(model.sense[i] or any(w and driven[j] for j, w in enumerate(links[:-1]))))
    check(all(on or value == 0 for on, value in zip(driven, prefix, strict=True)),
          'threshold: undriven row has nonzero prefix')
    # Ignore offsets common to all actions. They cannot change a choice.
    connected = [i for i, active in enumerate(driven)
                 if active and any(row[i] != model.motor[REST][i] for row in model.motor)]
    radius = abs(slope)*16
    step = model.gain
    check(step == 96 and all(w % step == 0 for row in model.motor for w in row),
          'threshold: private score increment changed')

    def limit(base):
        # Rest wins ties. Both histories must fit in the half-open interval
        # (-radius, radius] with one contrast <= 0 and the other > 0.
        if not slope:
            return 'zero_slope'
        if 2*radius <= step:
            return 'score_spacing'
        center = base[1][GATHER] - base[1][REST]
        positive = center % step or step
        if positive > radius or positive-step <= -radius:
            return 'base_residue'
        binary, seven, connected_seven = set(), set(), set()
        # Enumerating even impossible signs gives an upper bound. Requiring
        # undriven rows to stay at zero tightens it for the recorded prefix.
        for signs in product((-1, 0, 1), repeat=model.n):
            offset = model.score(signs)
            delta = center + offset[GATHER] - offset[REST]
            if not -radius < delta <= radius:
                continue
            binary.add(delta > 0)
            actions, _ = _choices(base, offset)
            if set(actions[::2]) != {REST, GATHER} or actions[1] not in (REST, GATHER):
                continue
            seven.add(actions[1])
            if all(on or sign == 0 for on, sign in zip(driven, signs, strict=True)):
                connected_seven.add(actions[1])
        if len(binary) < 2:
            return 'motor_weights'
        if len(seven) < 2:
            return 'other_actions'
        if len(connected_seven) < 2:
            return 'undriven_rows'
        return 'unresolved'

    bounds = {stock: limit(base) for stock, base in bases.items()}
    allowed = [stock for stock, bound in bounds.items() if bound == 'unresolved']
    return dict(driven_rows=sum(driven), relative_motor_rows=len(connected),
                scent_slope=slope, stock_bounds=bounds, relaxed_possible_stocks=allowed)


def _matched_energy(model, prefix, readings):
    """Reconstruct equal private inputs. Past scent is absent from both update laws."""
    genes = [sum(s[i] for s in model.strands if i < len(s)) for i in range(native.p.OFFSETS[model.n])]
    # Use the living scalar update and the historical replay independently.
    # The scent is a present-policy feature, absent from both update signatures.
    left, right = list(prefix), tuple(prefix)
    for energy in readings:
        left = needs.e.next_hidden(genes, left, energy)
        right = model.step(right, energy, False)
        check(tuple(left) == right, 'threshold: equal energy histories diverged')
    return right


def _subject(archive, record, inputs, outputs):
    cap, p = archive['capture'], record['person']
    model = native.Model(cap)
    _, width, prefix, prior, _, _ = native.p.decode(cap)
    readings = prior + p['bridge']
    check(len(readings) == 11 and len(prior) == 7 and p['uid'] == model.uid, 'threshold: input window')
    # Use the private channel only. The five living base contexts replace
    # the detached model's basal scores for every observation.
    model.base = [0]*7
    model.lookup.clear()
    segments = []

    def replay(energy, disabled=False):
        actor = native.Actor(model, disabled, segments, tuple(prefix))
        for value in energy:
            actor.receive(value)
        return actor.state, actor.scores()

    hidden, memory = replay(readings)
    check(segments[0][2][6][1:1+width] == model.initial and list(hidden) == p['hidden']
          and list(memory) == needs.memory(archive, p), 'threshold: factual checkpoint')
    check(_matched_energy(model, prefix, readings) == hidden, 'threshold: private update drift')
    bases = _context(record, memory)
    slope = p['policy'][16*GATHER+8] - p['policy'][16*REST+8]
    capacity = _capacity(model, bases, slope, prefix)
    rows = []
    # Keep the original segment order to bind the complete replay to
    # the recorded native inputs and outputs, including no-effect pairs.
    for lag in range(1, 12):
        value = readings[-lag]
        for kind, low, high in (('wide', 16, 128), ('local', max(1, value-1), value+1)):
            for disabled in (False, True):
                pair = []
                for x in (low, high):
                    altered = readings.copy()
                    altered[-lag] = x
                    pair.append(replay(altered, disabled))
                (left, lo), (right, hi) = pair
                if disabled and lag > width:
                    check(left == right, 'threshold: acyclic path exceeded width')
                for stock, base in bases.items():
                    a, b = _choices(base, lo), _choices(base, hi)
                    result = _classify(a, b)
                    check(not result['qualified'] or stock in capacity['relaxed_possible_stocks'],
                          'threshold: response exceeds relaxed bound')
                    rows.append(dict(seed=record['seed'], uid=p['uid'], stock=stock,
                                     loop='disabled' if disabled else 'native', kind=kind, lag=lag,
                                     low=low, high=high, offsets=[list(lo), list(hi)],
                                     actions=[a[0], b[0]], unique=[a[1], b[1]],
                                     state_changed=left != right, score_changed=lo != hi, **result))
    raw, expected = native.encode(model, segments)
    inputs.update(raw)
    outputs.update(expected)
    return dict(seed=record['seed'], uid=p['uid'], width=width, **capacity), rows, bases


def _counts(rows):
    counts = dict(pairs=len(rows), subjects=len({r['seed'] for r in rows}))
    for key in ('state_changed', 'score_changed', 'winner_changed', 'anchors',
                'middle_switched', 'qualified', 'strict'):
        counts[key] = sum(r[key] for r in rows)
    for key, label in (('qualified', 'qualifying_subjects'), ('strict', 'strict_subjects')):
        counts[label] = len({r['seed'] for r in rows if r[key]})
    return counts


def build(*, include_pairs=False):
    """Reconstruct the archived threshold grid. No compiler, provider or run state."""
    blobs = {}
    for name, digest in PINS.items():
        blob = (needs.HERE.parent / name).read_bytes()
        check(sha256(blob).hexdigest() == digest, 'threshold: source drift in ' + name)
        blobs[name] = blob
    controls = _controls()
    census = needs.verify()
    check(census['population'] == {'lost': 384, 'entry_loss': 2, 'exposed': 126},
          'threshold: entry coverage')
    selected = needs.n.assignments()[1]
    inputs, outputs = sha256(), sha256()
    subjects, pairs = [], []
    for archive, line in zip(selected, blobs['needs/data/entries.jsonl'].splitlines(), strict=True):
        record = json.loads(line)
        check(archive['seed'] == record['seed'], 'threshold: assignment drift')
        if record['person'] is None:
            continue
        subject, rows, bases = _subject(archive, record, inputs, outputs)
        if include_pairs:
            subject['bases'] = bases
        for loop in ('native', 'disabled'):
            subject[loop] = _counts([r for r in rows if r['loop'] == loop])
        subjects.append(subject)
        pairs.extend(rows)
    audit = json.loads(blobs['needs/data/history.json'])
    check(inputs.hexdigest() == audit['inputs_sha256'] and outputs.hexdigest() == audit['outputs_sha256'],
          'threshold: archived recurrence replay mismatch')
    check(len(subjects) == 126 and len(pairs) == 126 * 11 * 2 * 2 * len(STOCKS),
          'threshold: incomplete paired panel')
    bounds = Counter(bound for r in subjects for bound in r['stock_bounds'].values())
    result = dict(schema='eimf.threshold.v1', route='cpu.w32', scope='historical conditional readout',
                  population=dict(assigned=census['origins'], lost=384, entry_loss=2, entered=len(subjects)),
                  source_sha256={**PINS, **{'reversal/data/'+k+'.jsonl': v for k, v in needs.n.PIN.items()}},
                  controls=controls, replay=audit, subjects=subjects,
                  matched_energy=dict(subjects=len(subjects), updates=11*len(subjects),
                                      private_route='energy_only', independent_replay='identical'),
                  spacing_excluded_subjects=sum(32*abs(r['scent_slope']) <= 96 for r in subjects),
                  stock_bounds=dict(bounds),
                  relaxed_possible_subjects=sum(bool(r['relaxed_possible_stocks']) for r in subjects),
                  pairs_sha256=sha256(b''.join(map(emit, pairs))).hexdigest(),
                  limitations=['Artificial energy substitutions. Physical reachability is unknown.',
                               'No measured acquisition, fitness, benefit, reversal or GPU effect.'])
    result['groups'] = []
    for loop in ('native', 'disabled'):
        selected_pairs = [r for r in pairs if r['loop'] == loop]
        result[loop] = _counts(selected_pairs)
        for dimension in ('stock', 'kind', 'lag'):
            groups = {}
            for row in selected_pairs:
                groups.setdefault(row[dimension], []).append(row)
            for value, group in groups.items():
                result['groups'].append(dict(loop=loop, dimension=dimension, value=value, **_counts(group)))
    if include_pairs:
        result['pairs'] = pairs
    return result


def markdown(result):
    """A compact view. All primary figures count matched pairs unless marked otherwise."""
    n = result['population']['entered']
    lines = [
        '## T1 · Can history shift the middle choice while preserving both anchors?',
        '',
        f"CPU W32 · {result['population']['assigned']} origins, {result['population']['lost']} early "
        f"losses, {result['population']['entry_loss']} entry losses, {n} individuals assessed.",
        '',
        '| Private dynamics | Pairs | State changed | Scores changed | Action changed | Anchors preserved | Middle switched | Both | Strict | Subjects with both |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for loop, name in (('native', 'Intact'), ('disabled', 'Self-links removed')):
        c = result[loop]
        lines.append(f"| {name} | {c['pairs']} | {c['state_changed']} | {c['score_changed']} | "
                     f"{c['winner_changed']} | {c['anchors']} | {c['middle_switched']} | "
                     f"{c['qualified']} | {c['strict']} | {c['qualifying_subjects']} |")
    lines += [
        '',
        f"For {result['spacing_excluded_subjects']}/{n} subjects the private score step of 96 is "
        "at least as wide as the available interval between anchors. No two allowed offsets can "
        "straddle the middle threshold inside that interval, regardless of stock.",
        '',
        f"Allowing arbitrary signs on driven rows leaves {result['relaxed_possible_subjects']}/{n} "
        "subjects unresolved in one or more stocks. This bound applies to the five recorded contexts.",
        '',
        'Each subject and stock is counted at its first exclusion. '
        + ', '.join(f"{key.replace('_', ' ')} {value}" for key, value in sorted(result['stock_bounds'].items())) + '.',
        '',
        f"The scalar and recorded recurrence agree over {result['replay']['updates']:,} updates. "
        "Only energy enters this private update. Changing past scent labels alone while holding the "
        "energy sequence and starting state fixed cannot change the private state.",
        '',
        ' '.join(result['limitations']),
    ]
    return '\n'.join(lines)
