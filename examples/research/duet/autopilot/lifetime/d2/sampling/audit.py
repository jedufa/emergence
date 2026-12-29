"""Reconstruct choices and find matched losses before any physical split."""
from ...living import measure
from . import native as n

e, check = n.e, n.check


def policy(left):
    weights = [0]*112
    weights[0], weights[80] = (1, -1) if left else (-1, 1)
    return weights


def event(bit, left, arm, step, table):
    """The countdown advances on surviving rests. Terminal choices have no successor."""
    feedback, written, control, result, delay = -1, -1, 0, bit, left
    if step['alive']:
        if left:
            delay -= 1
        else:
            feedback = int(step['after'] > step['before'])
            written, delay = table['cells'][2*bit+feedback]
            if arm == 'retry3':
                written, delay = 0, 3*(1-feedback)
            control = int(arm in ('reset', 'sham'))
            result = 0 if arm == 'reset' else written
    return bit, left, feedback, written, control, result, delay


def branch(lines, person, arm, sign, quality, table, genes, gain, hazards):
    balance, health, hidden = person['energy'], person['health'], person['hidden']
    bit, left, steps, events = 0, table['initial'], [], []
    for t, value in enumerate(quality):
        tag, *parts = next(lines).split()
        check(tag == 'step', 'missing decision')
        d = e.unpack(list(map(int, parts)), person['width'])
        check((d['tick'], d['uid'], d['age'], d['site'], d['stock']) ==
              (e.ENTRY+t, person['uid'], person['age']+t, person['site'], 8), 'entry continuity')
        check((d['cue'], d['good'], d['before'], d['health'], d['hidden']) ==
              (1, value == sign, balance, health, hidden), 'physical input drift')
        e.validate_step(d, dict(person, policy=policy(left)), genes, gain)
        check(d['action'] == 5*(left == 0) and d['scores'][d['action']] == 32 and
              d['scores'].count(32) == 1 and not d['cue_flip'], 'nonunique or wrong action')
        fixed = (d['health'], d['remaining'], d['fee'], d['terrain'], *d['features'][4:6])
        check(hazards.setdefault(t, fixed) == fixed, 'health, hazard or charge disagreement')
        row = event(bit, left, arm, d, table)
        check(next(lines) == 'clock '+' '.join(map(str, row)), 'wrong state or intervention')
        check((d['after'] > balance) == (d['intake'] > 0), 'gain sign drift')
        steps.append(d)
        events.append(row)
        bit, left = row[-2:]
        balance, health, hidden = d['after'], d['remaining'], d['updated']
        if not d['alive']:
            break
    return steps, events


def match(full, reset):
    """Identify the first surviving loss after a gain. Positions here start at one."""
    steps, events = full
    other, cleared = reset
    gain = before = after = loss = wait6 = wait16 = 0
    history = {}
    for t, (d, row) in enumerate(zip(steps, events, strict=True), 1):
        bit, _, feedback, _, _, _, delay = row
        check(bit == int(bool(gain)), 'unrestricted bit lost history')
        if feedback == 1 and not gain:
            gain = t
        elif feedback == 0:
            delta = d['after']-d['before']
            check(delta < 0 and delay == (6 if gain else 16), 'bad sample delay')
            if not gain:
                history.setdefault(delta, t)
                wait16 += 1
            else:
                wait6 += 1
                if not loss:
                    loss = t
                if not before and delta in history:
                    before, after = history[delta], t
    diverged = retried = 0
    if not loss:
        check(steps == other, 'split without a history-dependent loss')
    else:
        row, alternative = events[loss-1], cleared[loss-1]
        check(row[0] == 1 and alternative[0] == 0 and row[2] == alternative[2] == 0
              and (row[-1], alternative[-1]) == (6, 16), 'unmatched delay')
        # The losing choice and all six following rests are physically identical.
        bound = loss+6
        check(steps[:bound] == other[:bound] and
              all(d['action'] == 0 for d in steps[loss:bound]), 'early physical split')
        check((len(steps) > bound) == (len(other) > bound), 'premature censoring')
        if len(steps) > bound:
            a, b = steps[bound], other[bound]
            check(all(a[k] == b[k] for k in ('before', 'hidden', 'health', 'features', 'good'))
                  and (a['action'], b['action']) == (5, 0), 'unmatched first retry')
            diverged = 1
        check(all(d['action'] == 0 for d in other[loss:loss+16]), 'early reset retry')
        if len(other) > loss+16:
            check(diverged and other[loss+16]['action'] == 5, 'missing reset retry')
            retried = 1
    return dict(first_gain=gain, loss=loss, diverged=diverged, both_retried=retried,
                before=before, after=after, wait16=wait16, wait6=wait6)


def inspect(archive, raw, original):
    uid = int(archive['capture']['agent'])
    check((original['seed'], original['uid']) == (archive['seed'], uid), 'historical identity')
    if original['person'] is None:
        check(raw == [f'lost {uid}'], 'entry replacement')
        for trial in n.TRIALS:
            for sign in (-1, 1):
                yield trial, sign, {arm: ([], []) for arm in n.ARMS}
        return
    start = raw.index('trial 0')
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
    lines, hazards, reference = iter(raw[start:]), {}, {}
    for i, trial in enumerate(n.TRIALS):
        check(next(lines) == f'trial {i}', 'missing schedule')
        quality = n.schedule(*trial)
        prior = {}
        for sign in (-1, 1):
            paths = {}
            for code, arm in enumerate(n.ARMS):
                check(next(lines) == f'branch {sign} {code}', 'branch order')
                table = tables.get(arm, tables['full'])
                path = branch(lines, person, arm, sign, quality, table, genes, gain, hazards)
                paths[arm] = path
                # A different offer cannot affect the physical prefix before
                # different intake, including when a changing offer is declined.
                e.common_prefix(prior.setdefault(arm, path[0]), path[0])
                e.common_prefix(reference.setdefault((sign, arm), path[0]), path[0])
            full, events = paths['full']
            sham, restored = paths['sham']
            check(full == sham and [v[:4]+v[5:] for v in events] ==
                  [v[:4]+v[5:] for v in restored], 'sham disagreement')
            if sign == 1:
                check(full == paths['no_bit'][0], 'unexpected good-start difference')
            yield trial, sign, paths
    check(next(lines, None) is None, 'unexpected extra events')
