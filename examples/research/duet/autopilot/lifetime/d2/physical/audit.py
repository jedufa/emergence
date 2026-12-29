"""Reconstruct every one-bit action and transition from the native recording."""
from ...living import measure
from . import native as n

e, check = n.e, n.check


def action(code, state, positive):
    return 5*((code >> (2*state+int(positive))) & 1)


def coefficients(code, state):
    """Solve both desired endpoint scores for the two feature weights."""
    low, high = (1 if action(code, state, sign) == 5 else -1 for sign in (False, True))
    policy = [0]*112
    policy[80], policy[88] = (high+low)//2, high-low
    policy[0], policy[8] = -policy[80], -policy[88]
    return policy


def update(code, state, arm, step):
    if not step['alive']:
        return -1, state
    feedback = int(arm != 'nonpositive' and step['after'] > step['before'])
    index = 2*state+int(step['features'][8] > 0)
    return feedback, 0 if arm == 'frozen' else (code >> (2*index+feedback)) & 1


def branch(lines, person, arm, initial, schedule, first, second, table, genes, gain, hazards):
    balance, health, hidden = person['energy'], person['health'], person['hidden']
    state, steps = 0, []
    for t, (cue, irrelevant) in enumerate(schedule):
        if arm == 'inverted' and t in (first, first+second):
            state ^= 1
        target = -initial if first <= t < first+second else initial
        good = (irrelevant if arm == 'scrambled' else cue) == target
        tag, *parts = next(lines).split()
        check(tag == 'step', 'missing decision')
        d = e.unpack(list(map(int, parts)), person['width'])
        check((d['tick'], d['uid'], d['age'], d['site'], d['stock']) ==
              (e.ENTRY+t, person['uid'], person['age']+t, person['site'], 8), 'entry continuity')
        check((d['cue'], d['good'], d['before'], d['health'], d['hidden']) ==
              (cue, good, balance, health, hidden), 'physical input drift')
        policy = coefficients(table['A'], state)
        e.validate_step(d, dict(person, policy=policy), genes, gain)
        intended = action(table['A'], state, cue > 0)
        check(d['action'] == intended and d['scores'][intended] == 32 and
              sorted(d['scores']) == [-32, 0, 0, 0, 0, 0, 32], 'nonunique or wrong action')
        # All choices stay on the original site. Compare the health and fee
        # trajectories on every overlapping tick across all copies.
        fixed = (d['health'], d['remaining'], d['fee'], d['terrain'], *d['features'][4:6])
        check(hazards.setdefault(t, fixed) == fixed, 'health, hazard or charge disagreement')
        feedback, after = update(table['T'], state, arm, d)
        check(next(lines) == f'bit {state} {feedback} {after}', 'wrong feedback or state')
        if arm == 'full':
            # At stock 8 a good gather always raises energy and a bad one
            # always lowers it. The selected full code agrees with the prior
            # direction-flip rule on these reachable outcomes.
            check((after != state) == n.ref.update('energy', d), 'energy rule equivalence')
        steps.append(d)
        state = after
        balance, health, hidden = d['after'], d['remaining'], d['updated']
        if not d['alive']:
            break
    return steps


def inspect(archive, raw, original):
    ids = [(family, sign, arm) for family in n.FAMILIES for sign in (-1, 1) for arm in n.ARMS]
    uid = int(archive['capture']['agent'])
    check((original['seed'], original['uid']) == (archive['seed'], uid), 'historical identity')
    if original['person'] is None:
        check(raw == [f'lost {uid}'], 'entry replacement')
        return {key: [] for key in ids}
    start = raw.index('family 0')
    setup = measure.parse(raw[:start], archive)
    person = setup['person']
    check(person == original['person'] and setup['fixtures'] == original['fixtures'] and
          not setup['paths'] and not setup['steps'], 'changed entry or calibration')
    e.fixtures(setup['fixtures'], person)
    strands, width, _, _, _, gain = e.late.p.decode(archive['capture'])
    offsets = e.late.p.OFFSETS
    genes = [sum(side[i] for side in strands if i < len(side)) for i in range(offsets[width])]
    for offset in offsets[:width]:
        genes[offset+2:offset+9] = [0]*7
    selected = n.selection()
    lines = iter(raw[start:])
    paths, hazards = {}, {}
    for index, (family, (first, second)) in enumerate(n.FAMILIES.items()):
        check(next(lines) == f'family {index}', 'missing schedule')
        schedule = n.schedule(archive['seed'], family)
        for sign in (-1, 1):
            for code, arm in enumerate(n.ARMS):
                check(next(lines) == f'branch {sign} {code}', 'branch order')
                table = selected['additive' if arm == 'additive' else 'full']
                paths[family, sign, arm] = branch(lines, person, arm, sign, schedule, first, second,
                                                  table, genes, gain, hazards)
            full = paths[family, sign, 'full']
            e.common_prefix(full, paths[family, sign, 'scrambled'])
            check(full[:first] == paths[family, sign, 'inverted'][:first], 'early inversion')
        for arm in n.ARMS:
            e.common_prefix(paths[family, -1, arm], paths[family, 1, arm])
    check(next(lines, None) is None and list(paths) == ids, 'trailing events or missing copy')
    return paths
