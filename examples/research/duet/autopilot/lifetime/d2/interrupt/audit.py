"""Reconstruct the native actions, health, energy and recorded bit interventions."""
from ...living import measure
from . import native as n

e, check = n.e, n.check


def action(code, state, cue):
    return 5*((code >> (3*state+1+cue)) & 1)


def policy(code, state):
    """Interpolate the two possible constant rows and four threshold rows."""
    low, middle, high = [action(code, state, x) for x in (-1, 0, 1)]
    check(low != high or low == middle, 'nonmonotone action')
    offset = 1 if middle else -1
    slope = 4*((high > low)-(high < low))
    result = [0]*112
    result[0], result[8], result[80], result[88] = -offset, -slope, offset, slope
    return result


def update(code, state, cue, gain):
    return (code >> (2*(3*state+1+cue)+gain)) & 1


def event(state, d, arm, end_pause, code):
    if not d['alive']:
        return state, -1, -1, 0, state
    gain = int(d['after'] > d['before'])
    value = update(code, state, d['features'][8]//16, gain)
    control = int(arm in ('sham', 'reset') and end_pause)
    return state, gain, value, control, 0 if control and arm == 'reset' else value


def offers(pairs, gap, sign, arm):
    for phase in range(3):
        target = -sign if phase == 1 else sign
        sequence = pairs[16*phase:16*phase+16]
        for i, (cue, other) in enumerate(sequence):
            if i == 8:
                for _ in range(gap):
                    yield 0, False
            yield cue, (other if arm == 'scrambled' else cue) == target


def branch(lines, person, arm, sign, pairs, gap, table, genes, gain, hazards):
    balance, health, hidden = person['energy'], person['health'], person['hidden']
    state, steps, bits = 0, [], []
    for t, (cue, good) in enumerate(offers(pairs, gap, sign, arm)):
        tag, *parts = next(lines).split()
        check(tag == 'step', 'missing decision')
        d = e.unpack(list(map(int, parts)), person['width'])
        check((d['tick'], d['uid'], d['age'], d['site'], d['stock']) ==
              (e.ENTRY+t, person['uid'], person['age']+t, person['site'], 8), 'entry continuity')
        check((d['cue'], d['good'], d['before'], d['health'], d['hidden']) ==
              (cue, good, balance, health, hidden), 'physical input drift')
        e.validate_step(d, dict(person, policy=policy(table['A'], state)), genes, gain)
        intended = action(table['A'], state, cue)
        check(d['action'] == intended and d['scores'][intended] > 0 and
              d['scores'].count(max(d['scores'])) == 1, 'nonunique or wrong action')
        fixed = (d['health'], d['remaining'], d['fee'], d['terrain'], *d['features'][4:6])
        check(hazards.setdefault(t, fixed) == fixed, 'health, hazard or charge disagreement')
        bit = event(state, d, arm, (t+1) % (16+gap) == 8+gap, table['T'])
        check(next(lines) == 'bit '+' '.join(map(str, bit)), 'wrong state or intervention')
        if not cue:
            check(d['action'] == 0 and d['after'] == balance-d['fee'], 'pause ledger')
            if d['alive']:
                expected = 0 if arm in ('one_step', 'additive') else state
                check(bit[1] == 0 and bit[2] == expected, 'pause transition')
        steps.append(d)
        bits.append(bit)
        state = bit[-1]
        balance, health, hidden = d['after'], d['remaining'], d['updated']
        if not d['alive']:
            break
    return steps, bits


def controls(paths, gap, sign):
    full, bits = paths[gap, sign, 'full']
    reset = paths[gap, sign, 'reset'][0]
    sham, restored = paths[gap, sign, 'sham']
    check(full == sham and [v[:3]+v[4:] for v in bits] == [v[:3]+v[4:] for v in restored],
          'sham disagreement')
    # These selected rules differ on a pause, but both reach the same
    # cleared bit before the next signed choice. No scoring intervention
    # changes the action at zero. Compare every physical field.
    check(reset == paths[gap, sign, 'one_step'][0], 'one-step equivalent reset')
    check(full[:8+gap] == reset[:8+gap], 'early intervention')
    if len(full) > 8+gap:
        p, q = full[8+gap], reset[8+gap]
        check(all(p[k] == q[k] for k in ('before', 'health', 'site', 'features', 'hidden', 'good')),
              'unequal pre-choice inputs after first pause')
    e.common_prefix(full, paths[gap, sign, 'scrambled'][0])


def inspect(archive, raw, original):
    ids = [(gap, sign, arm) for gap in n.GAPS for sign in (-1, 1) for arm in n.ARMS]
    uid = int(archive['capture']['agent'])
    check((original['seed'], original['uid']) == (archive['seed'], uid), 'historical identity')
    if original['person'] is None:
        check(raw == [f'lost {uid}'], 'entry replacement')
        return {key: ([], []) for key in ids}
    start = raw.index('gap 4')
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
    tables = n.selection()
    lines, paths, hazards = iter(raw[start:]), {}, {}
    for gap in n.GAPS:
        check(next(lines) == f'gap {gap}', 'missing schedule')
        pairs = n.schedule(archive['seed'], gap)
        for sign in (-1, 1):
            for code, arm in enumerate(n.ARMS):
                check(next(lines) == f'branch {sign} {code}', 'branch order')
                table = tables[arm] if arm in tables else tables['full']
                paths[gap, sign, arm] = branch(lines, person, arm, sign, pairs, gap,
                                                table, genes, gain, hazards)
            controls(paths, gap, sign)
        for arm in n.ARMS:
            e.common_prefix(paths[gap, -1, arm][0], paths[gap, 1, arm][0])
    check(next(lines, None) is None and list(paths) == ids, 'trailing events or missing copy')
    return paths
