"""Match native decisions against the signed-state ledger and historical fixtures."""
from ...living import measure
from ..physical.audit import coefficients
from . import native as n

check, e = n.check, n.e


def branch(lines, person, genes, gain, expected):
    steps, hidden = [], person['hidden']
    for i, row in enumerate(expected):
        tag, *parts = next(lines).split()
        check(tag == 'step', 'missing decision')
        d = e.unpack(list(map(int, parts)), person['width'])
        check((d['tick'], d['uid'], d['age'], d['site'], d['stock'], d['hidden']) ==
              (e.ENTRY+i, person['uid'], person['age']+i, person['site'], 8, hidden), 'entry drift')
        check(all(d[k] == value for k, value in row.items() if k not in ('latent', 'event')),
              'physical calculation differs')
        event = row['event']
        policy = coefficients(2 if event[0] > 0 else 1, 0)
        e.validate_step(d, dict(person, policy=policy), genes, gain)
        check(sorted(d['scores']) == [-32, 0, 0, 0, 0, 0, 32] and d['cue_flip'], 'motor scores')
        check(next(lines) == 'state '+' '.join(map(str, event)), 'state or feedback')
        hidden = d['updated']
        steps.append(d)
    return steps


def inspect(archive, raw, original, cases):
    uid = int(archive['capture']['agent'])
    check((original['seed'], original['uid']) == (archive['seed'], uid), 'historical identity')
    person = original['person']
    if not person:
        check(raw == [f'lost {uid}'], 'entry replacement')
        return
    start = raw.index('trial 0')
    setup = measure.parse(raw[:start], archive)
    check(person == setup['person'] and setup['fixtures'] == original['fixtures'] and
          not setup['paths'] and not setup['steps'], 'changed entry or calibration')
    e.fixtures(setup['fixtures'], person)
    strands, width, _, _, _, gain = e.late.p.decode(archive['capture'])
    offsets = e.late.p.OFFSETS
    genes = [sum(side[i] for side in strands if i < len(side)) for i in range(offsets[width])]
    for offset in offsets[:width]:
        genes[offset+2:offset+9] = [0]*7
    lines, independent = iter(raw[start:]), {}
    for trial, (noise, index) in enumerate(n.TRIALS):
        check(next(lines) == f'trial {trial}', 'missing schedule')
        paths = {}
        for sign in (-1, 1):
            panel = cases[noise, index, sign]
            for code, arm in enumerate(n.ARMS):
                check(next(lines) == f'branch {sign} {code}', 'branch order')
                path = branch(lines, person, genes, gain, panel[arm])
                paths[sign, arm] = path
                if noise == 'independent':
                    independent[index, sign, arm] = path
                else:
                    e.common_prefix(independent[index, sign, arm], path)
            check(paths[sign, 'k2'] == paths[sign, 'sham'] and
                  paths[sign, 'k1'] == paths[sign, 'collapse'], 'intervention mismatch')
            e.common_prefix(paths[sign, 'k2'], paths[sign, 'coin'])
        for arm in n.ARMS:
            e.common_prefix(paths[-1, arm], paths[1, arm])
        check(paths[-1, 'coin'] == paths[1, 'coin'], 'latent label leaked')
    check(next(lines, None) is None, 'trailing observations')
