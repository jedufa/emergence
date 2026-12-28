"""Rebuild sensor and dated parent contrasts from the eight measured cells."""
import re

from .records import count, expect, same


# Coordinates are presence of the child, payment by A and payment by B.
CELLS = {
    (1,1,1):'sham', (1,1,0):'refund_b', (1,0,1):'refund_a', (1,0,0):'refund',
    (0,1,1):'escrow', (0,1,0):'pay_a', (0,0,1):'pay_b', (0,0,0):'reserve',
}
BASES = set(CELLS.values())
LOSS_ORDER = ('reserve','refund_a','refund_b','pay_a','pay_b','escrow','refund')


def decode(op):
    """Return original cell and optional (sensor, barred parent, barred tick)."""
    match = re.fullmatch(r'(.+?)(?:_sense_([ab])|_bar_([ab])_at_([1-9][0-9]{0,4}))',op)
    if not match:
        return op,None,None,None
    cell,sensor,barred,t = match.groups()
    expect(cell in BASES, 'relay outside the payment cube')
    return cell,sensor,barred,int(t) if t else None


def _pairs(ends):
    # Scan each axis in the registered order of the other two coordinates.
    for who in ('a','b'):
        for keep,other in [(1,1),(0,1),(0,0),(1,0)]:
            paid,free = (CELLS[(keep,q,other) if who=='a' else (keep,other,q)] for q in (1,0))
            if bool(ends[paid]) != bool(ends[free]):
                yield dict(parent=who,paid=paid,free=free)
                break


def _mating(family, parent, birth):
    row = family[parent]
    m = row['first_mating']
    expect(bool(count(row['offspring_count'])) == (m is not None), 'mating and offspring disagree')
    if m is not None:
        expect(set(m)=={'tick','mate','child'} and birth < count(m['tick'],14400)
               and 0 < count(m['mate']) < count(m['child']) and m['mate'] != row['uid']
               and row['uid'] < m['child'], 'invalid first mating')
        return m['tick'],m['mate']
    return None


def plan(ends, families, birth):
    sensors, matings = [], []
    if families:
        sensors = list(_pairs(ends))
        first = {p:_mating(families['sham'],p,birth) for p in ('a','b')}
        for base in LOSS_ORDER:
            if ends[base]:
                continue
            observed = families[base]
            candidates = []
            for p in ('a','b'):
                new = _mating(observed,p,birth)
                if new and new != first[p]:
                    candidates.append((new[0],p))
            if candidates:
                tick,p = min(candidates)
                adjacent = tick+1 if tick == birth+1 else tick-1
                matings.append(dict(base=base,parent=p,control=adjacent,**observed[p]['first_mating']))
            if len(matings)==2:
                break
    return dict(sensors=sensors,matings=matings,repeat=[])


def requests(plan):
    for pair in plan['sensors']:
        for side in ('paid','free'):
            yield pair[side]+'_sense_'+pair['parent']
    for event in plan['matings']:
        for t in (event['tick'],event['control']):
            yield f"{event['base']}_bar_{event['parent']}_at_{t}"


def extension(plan, ends, covered):
    """Choose one matched rescue. Dated rescues require a failed adjacent exclusion."""
    eligible = []
    for op in requests(plan):
        base,sensor,barred,t = decode(op)
        if not ends[op] or ends[base]:
            continue
        if barred:
            event = next(m for m in plan['matings'] if m['base']==base)
            if t != event['tick'] or ends[f"{base}_bar_{barred}_at_{event['control']}"]:
                continue
        eligible.append((bool(sensor),base,op))
    if not eligible:
        return []
    _,base,op = min(eligible,key=lambda item:item[0])
    return [k for k in (base,op) if k not in covered]


def verify_arm(item, context):
    """The named cell must be measured on the very same field, with a shared past."""
    op = item['op']
    base,sensor,barred,tick = decode(op)
    if base == op:
        if op in BASES:
            context[op] = item['frames']
        return
    birth = item['target']['tick']
    expect(base in context,'unmatched relay')
    # When a recording ends before the scheduled exclusion the entire
    # available prefix must still agree. A sensor swap leaves energy unchanged.
    stop = tick if barred else birth+1
    expect(context[base][:stop] == item['frames'][:stop], 'relay diverged too early')
    if barred:
        uid = item['target'][barred]
        first = item['family'][barred]['first_mating']
        expect((not first or first['tick'] != tick) and not any(
            r['uid']==uid and r['tick']==tick and r['mate'] for r in item['local']),
            'barred parent mated at the target')
    if sensor:
        for row in item['local']:
            if row['tick']==birth and row['uid']==item['target'][sensor]:
                same([row['energy'],row['sensor']],
                     [item['receipt']['after_'+sensor],item['receipt']['sensor_'+sensor]],
                     'parent sensor disagrees with receipt')
