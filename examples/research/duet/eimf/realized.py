"""Reconcile a private readout limit with observed CPU decisions and harvests."""

from collections import Counter
from itertools import product
import json

from ..autopilot.lifetime.ecology import run as ecology, supply
from ..autopilot.lifetime.reversal import native
from . import threshold
from .threshold import GATHER, REST, check, needs


PINS = {
    'data/summary.json': 'c320cb37450bb84f3ac1607f629e29cef63d34d5dcadda6210f14e4a5f6aa901',
    'stock/summary.json': '2910ecd0d5fbde0f6d47b727e365fe025e64d44fe9858f35152595820995a410',
}


def _spacing(choices, weights):
    """Smallest nonzero separation of relaxed private contrasts, or None for a singleton."""
    values = sorted({sum(s*w for s, w in zip(signs, weights, strict=True))
                     for signs in product(*choices)})
    return min((b-a for a, b in zip(values, values[1:])), default=None)


def _future_bound(archive, record):
    """Necessary condition at any matched present following the saved entry."""
    check(threshold.CUES == (-16, 0, 16) and REST == 0 and GATHER == 5,
          'realized: unexpected scent grid or tie order')
    person = record['person']
    model = native.Model(archive['capture'])
    slope = person['policy'][16*GATHER+8] - person['policy'][16*REST+8]
    weights = [g-r for g, r in zip(model.motor[GATHER], model.motor[REST], strict=True)]
    check(model.gain == 96 and all(w % 96 == 0 for w in weights), 'realized: gain drift')
    relaxed, invariant = [], []
    for i, (sense, links, initial) in enumerate(zip(
            model.sense, model.links, person['hidden'], strict=True)):
        # A zero row with no input remains zero, including via its diagonal.
        undriven = (not sense and not initial and
                    all(not w or relaxed[j] == (0,) for j, w in enumerate(links[:-1])))
        signs = (0,) if undriven else (-1, 0, 1)
        relaxed.append(signs)
        # A nonzero sensory sign survives every positive energy input if
        # it already holds, no other row enters, and self-feedback cannot
        # oppose it. Every other case retains its conservative relaxation.
        fixed = (sense and native.sign(initial) == sense and links[-1] >= 0
                 and not any(links[:-1]))
        invariant.append((sense,) if fixed else signs)
    step = _spacing(relaxed, weights)
    tightened = _spacing(invariant, weights)
    width = 32 * abs(slope)
    # Keep every sufficient exclusion. Only the first is used for disjoint counts.
    flags = dict(score_spacing=width <= 96, constant_contrast=step is None,
                 motor_spacing=step is not None and step >= width,
                 invariant_sign=(invariant != relaxed and
                                 (tightened is None or tightened >= width)))
    reasons = [key for key, holds in flags.items() if holds]
    return dict(seed=record['seed'], uid=person['uid'], slope=slope, width=width,
                contrast_weights=weights, minimum_step=step, minimum_step_after_invariants=tightened,
                allowed_signs=[list(s) for s in invariant], exclusions=reasons,
                reason=reasons[0] if reasons else 'unresolved')


def _panel():
    # This cohort has entry states but lacks released per-step traces.
    blobs = {}
    for path, digest in threshold.PINS.items():
        raw = (needs.HERE.parent / path).read_bytes()
        check(ecology.digest(raw) == digest, 'realized: archive drift in ' + path)
        blobs[path] = raw
    verified = needs.verify()
    subjects = []
    for archive, line in zip(needs.n.assignments()[1], blobs['needs/data/entries.jsonl'].splitlines(),
                             strict=True):
        record = json.loads(line)
        check(archive['seed'] == record['seed'], 'realized: seed drift')
        if record['person'] is not None:
            subjects.append(_future_bound(archive, record))
    check(len(subjects) == verified['population']['exposed'] == 126, 'realized: coverage')
    return dict(assigned=verified['origins'], population=verified['population'],
                subjects=subjects, bounds=dict(Counter(r['reason'] for r in subjects)),
                source_sha256={**threshold.PINS, **{'reversal/data/'+k+'.jsonl': v
                                                     for k, v in needs.n.PIN.items()}})


def _inputs(step):
    f = step['features'].copy()
    f[1] = ecology.clip(step['before']//8-16)
    return f


def _context(model, policy, step):
    features = _inputs(step)
    bases = []
    for cue in threshold.CUES:
        features[8] = cue
        bases.append(needs.dot(policy, features, [0]*7))
    choices = threshold._choices(bases, model.score(step['hidden']))
    check(choices[0][step['cue']+1] == step['action'], 'realized: factual winner drift')
    return bases, choices


def _branch(model, policy, key, trace, horizon, prefix):
    contexts = {}
    choices = []
    for step in trace:
        base, choice = _context(model, policy, step)
        contexts[step['tick']] = base
        choices.append(choice)
    slope = policy[16*GATHER+8] - policy[16*REST+8]
    capacity = threshold._capacity(model, contexts, slope, prefix)
    counts = dict(scheduled=horizon, decisions=len(trace), missed=horizon-len(trace),
                  terminal=int(bool(trace) and not trace[-1]['alive']),
                  gathered=sum(d['action'] == GATHER for d in trace),
                  beneficial_updates=sum(d['alive'] and d['intake'] > 0 for d in trace),
                  harmful_updates=sum(d['alive'] and d['intake'] < 0 for d in trace),
                  harvest_then_choice=sum(d['action'] == GATHER for d in trace[:-1]),
                  actual_middle_offers=sum(d['cue'] == 0 for d in trace),
                  predicted_anchor_split=sum(set(a[::2]) == {REST, GATHER} for a, _ in choices),
                  predicted_middle_gather=sum(a[1] == GATHER for a, _ in choices),
                  predicted_middle_rest=sum(a[1] == REST for a, _ in choices),
                  unresolved=len(capacity['relaxed_possible_stocks']))
    return dict(**key, slope=slope, driven_rows=capacity['driven_rows'],
                relative_motor_rows=capacity['relative_motor_rows'],
                exclusions=dict(Counter(capacity['stock_bounds'].values())), counts=counts), choices


def _swap(a, b, fa, fb, policy):
    """Exchange one differing input at a time, then all non-energy inputs."""
    def winners(indices):
        delta = [sum((fb[j]-fa[j])*policy[16*i+j] for j in indices) for i in range(7)]
        return [native.winner([s+d for s, d in zip(a['scores'], delta, strict=True)]),
                native.winner([s-d for s, d in zip(b['scores'], delta, strict=True)])]

    changed = [i for i in range(16) if fa[i] != fb[i]]
    swapped = [i for i in changed if winners([i]) == [b['action'], a['action']]]
    return dict(tick=a['tick'], actions=[a['action'], b['action']],
                energy_bins=[fa[1], fb[1]], changed_features=changed,
                sufficient_single_features=swapped,
                predicted_after_swap=winners([1]),
                predicted_after_other_inputs_swap=winners([i for i in changed if i != 1]))


def _pair(key, left, right, outputs, model, policy):
    """Pair opposite initial mappings of the same UID on the switch arm only."""
    keys = ('both_live opposite_harvest both_updated updated_then_choice '
            'later_choice later_different_action later_private_difference later_motor_difference '
            'energy_swap_both_ways other_swap_both_ways no_single_feature visible_match physical_match '
            'private_difference score_difference action_difference middle_exchange joint').split()
    counts = Counter(dict.fromkeys(keys, 0))
    prior = first_update = first_match = None
    splits, updates, matches = [], [], []
    for i, (a, b) in enumerate(zip(left, right)):
        check((a['tick'], a['uid'], a['age'], a['cue']) == (b['tick'], b['uid'], b['age'], b['cue'])
              and a['good'] != b['good'], 'realized: opposite schedule drift')
        counts['both_live'] += 1
        # Use the exposure *before* this choice. An outcome cannot be used
        # retroactively, even if a later record shares the same observations.
        if prior is not None:
            counts['later_choice'] += 1
            fa, fb = _inputs(a), _inputs(b)
            counts['later_private_difference'] += a['hidden'] != b['hidden']
            counts['later_motor_difference'] += model.score(a['hidden']) != model.score(b['hidden'])
            if a['action'] != b['action']:
                counts['later_different_action'] += 1
                intervention = _swap(a, b, fa, fb, policy)
                splits.append(intervention)
                reversed_actions = [b['action'], a['action']]
                counts['energy_swap_both_ways'] += 1 in intervention['sufficient_single_features']
                counts['no_single_feature'] += not intervention['sufficient_single_features']
                other = intervention['predicted_after_other_inputs_swap']
                counts['other_swap_both_ways'] += other == reversed_actions
            visible = fa == fb
            counts['visible_match'] += visible
            if visible and all(a[k] == b[k] for k in ('site', 'before', 'health', 'stock', 'terrain',
                                                       'fee', 'features')):
                counts['physical_match'] += 1
                matches.append(a['tick'])
                counts['private_difference'] += a['hidden'] != b['hidden']
                counts['score_difference'] += a['scores'] != b['scores']
                counts['action_difference'] += a['action'] != b['action']
                contrast = threshold._classify(outputs[1][i], outputs[-1][i])
                counts['middle_exchange'] += contrast['middle_switched']
                counts['joint'] += contrast['qualified']
                if first_match is None:
                    first_match = dict(tick=a['tick'], preceding_harvest_tick=prior,
                                       actions=[a['action'], b['action']])
        if a['intake'] * b['intake'] < 0:
            counts['opposite_harvest'] += 1
            if a['alive'] and b['alive']:
                counts['both_updated'] += 1
                counts['updated_then_choice'] += i+1 < min(len(left), len(right))
                prior = a['tick']
                updates.append(prior)
                if first_update is None:
                    first_update = dict(tick=prior, intake=[a['intake'], b['intake']],
                                        resulting_energy=[a['after'], b['after']])
    return dict(**key, counts=dict(counts), first_opposite_update=first_update,
                first_matched_choice=first_match, opposite_update_ticks=updates,
                matched_choice_ticks=matches, action_splits=splits)


def _sum(rows):
    counts = Counter()
    for row in rows:
        counts.update(row['counts'])
    return dict(counts)


def build():
    """Read only the historical CPU records. Repeated copies stay nested by origin."""
    for path, digest in PINS.items():
        check(ecology.digest((ecology.HERE/path).read_bytes()) == digest, 'realized: metadata drift')
    manifest = supply.verify(ecology.HERE/'stock')
    sources = {'data/receipts.jsonl': manifest['reference_sha256']}
    sources.update({f'stock/{name}': digest for name, digest in manifest['sha256'].items()
                    if name.endswith('.jsonl')})
    archived = ecology.assignments()
    branches, pairs = [], []
    for stock in threshold.STOCKS:
        path = 'data/receipts.jsonl' if stock == 'abundant' else f'stock/stock{stock}.jsonl'
        raw = (ecology.HERE/path).read_bytes()
        check(ecology.digest(raw) == sources[path], 'realized: record drift')
        for line, origin in zip(raw.splitlines(), archived, strict=True):
            receipt = json.loads(line)
            traces = ecology.audit(receipt, origin)
            policy = receipt['person']['policy']
            capture = origin['capture']
            model = native.Model(capture)
            model.base = [0]*7
            model.lookup.clear()
            prefix = native.p.decode(capture)[2]
            horizon = len(ecology.schedule(origin['seed'])[3])
            key = dict(seed=origin['seed'], uid=receipt['uid'], stock=stock)
            outputs = {}
            for (sign, arm), trace in traces.items():
                branch, choices = _branch(model, policy, dict(**key, arm=arm, polarity=sign),
                                          trace, horizon, prefix)
                branches.append(branch)
                if arm == 'switch':
                    outputs[sign] = choices
            pairs.append(_pair(key, traces[1, 'switch'], traces[-1, 'switch'], outputs, model, policy))
    check(len(branches) == 240 and len(pairs) == 20, 'realized: incomplete archive')
    panel = _panel()
    check({o['seed'] for o in archived}.isdisjoint(r['seed'] for r in panel['subjects']),
          'realized: shared seed between panels')
    return dict(schema='eimf.realized.v1', route='cpu.w32', panel=panel,
                scope='isolated historical CPU decision records and separate entry-state bounds',
                trace_sha256={**PINS, **sources, 'longitudinal': ecology.ARCHIVE_HASH},
                origins=len(archived), all_arms=_sum(branches),
                sensory_path_subjects=len({r['seed'] for r in branches if r['driven_rows']}),
                private_motor_path_subjects=len({r['seed'] for r in branches if r['relative_motor_rows']}),
                arms={arm: _sum([r for r in branches if r['arm'] == arm]) for arm in ecology.ARMS},
                opposite=_sum(pairs), pairs=pairs, branches=branches,
                limitations=['The pilot has four selected subjects. Copies share their origin.',
                             'Three-cue readout is counterfactual. No threshold task was administered.',
                             'Matched fields cover recorded observations only. No causal learning claim.'])


def markdown(result):
    panel, a = result['panel'], result['all_arms']
    s, p = result['arms']['switch'], result['opposite']
    lines = [
        '## What happened after opposite harvests?',
        '',
        f"On {result['origins']} earlier CPU subjects, {a['decisions']:,} decisions covered all "
        f"{len(result['branches'])} copies, including repeated controls. The relaxed private "
        f"threshold bound left {a['unresolved']} decision contexts unresolved.",
        '',
        f"Switched copies made {s['decisions']:,}/{s['scheduled']:,} scheduled decisions, "
        f"gathered {s['gathered']} times and received {s['beneficial_updates']} beneficial "
        f"and {s['harmful_updates']} harmful harvests followed by a surviving update.",
        '',
        f"Among {p['both_live']} paired decisions, {p['opposite_harvest']} delivered opposite "
        f"harvests and {p['both_updated']} left both copies alive. Of {p['later_choice']} later "
        f"pairs after opposing updates, {p['visible_match']} matched on policy inputs and "
        f"{p['physical_match']} also matched on recorded physical fields. Those yielded "
        f"{p['action_difference']} actual action differences and {p['joint']} joint threshold cases.",
        '',
        f"Across all {p['later_choice']} later pairs, private values differed {p['later_private_difference']} "
        f"times and private motor contributions differed {p['later_motor_difference']} times. "
        f"{result['private_motor_path_subjects']}/{result['origins']} subjects had an energy path "
        "through private rows to unequal action weights. Exchanging only the current energy bins "
        f"in frozen scores exchanged both winners in {p['energy_swap_both_ways']}/"
        f"{p['later_different_action']} observed action splits. Swapping all other current policy "
        f"inputs together did so in {p['other_swap_both_ways']}/{p['later_different_action']}. "
        f"In {p['no_single_feature']} splits, no individual input achieved this alone.",
        '',
        f"A separate panel has {panel['population']['exposed']} entry states. Holding current inputs "
        "fixed between histories, the first sufficient exclusions under positive surviving energy "
        "and persistent private dynamics were "
        + ', '.join(f"{key.replace('_', ' ')} {value}" for key, value in sorted(panel['bounds'].items())) + '.',
        '',
        ' '.join(result['limitations']),
    ]
    return '\n'.join(lines)
