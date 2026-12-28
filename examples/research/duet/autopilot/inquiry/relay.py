"""Follow a contrast into an earlier reading or a particular later mating.

These tests were designed on the historical regression while the fresh
population was sealed. Every input comes from a measured arm of that event.
"""

# For each parent, hold child presence and the other parent's fee constant.
# Prefer the intact history, then a matched comparison without the child.
PAIRS = {
    'a': (('sham','refund_a'),('escrow','pay_b'),('pay_a','reserve'),('refund_b','refund')),
    'b': (('sham','refund_b'),('escrow','pay_a'),('pay_b','reserve'),('refund_a','refund')),
}
LOSSES = ('reserve','refund_a','refund_b','pay_a','pay_b','escrow','refund')


def schedule(ends, records):
    probes = dict(sensors=[], matings=[], repeat=[])
    for parent in ('a','b'):
        for paid,free in PAIRS[parent]:
            if bool(ends[paid])!=bool(ends[free]):
                probes['sensors'].append(dict(parent=parent,paid=paid,free=free))
                break
    original = records['sham']['family']
    t = records['sham']['target']['tick']
    for base in LOSSES:
        if ends[base]:
            continue
        options = []
        for parent in ('a','b'):
            mating = records[base]['family'][parent]['first_mating']
            prior = original[parent]['first_mating']
            if mating and (not prior or (mating['tick'],mating['mate'])!=(prior['tick'],prior['mate'])):
                options.append((mating['tick'],parent,mating))
        if options:
            tick,who,mating = min(options)
            control = tick-1 if tick>t+1 else tick+1
            probes['matings'].append(dict(base=base,parent=who,control=control,**mating))
        if len(probes['matings'])==2:
            break
    return probes


def block(m,placebo=False):
    return f"{m['base']}_bar_{m['parent']}_at_{m['control' if placebo else 'tick']}"


def sense(pair,name):
    return pair[name]+'_sense_'+pair['parent']


def operations(probes):
    for p in probes['sensors']:
        yield sense(p,'paid')
        yield sense(p,'free')
    for m in probes['matings']:
        yield block(m)
        yield block(m,True)


def repetition(probes, ends, present):
    """Repeat one rescue, retaining its matched base. Require a negative adjacent control."""
    for m in probes['matings']:
        if ends[block(m)] and not ends[block(m,True)]:
            return [k for k in (m['base'],block(m)) if k not in present]
    for p in probes['sensors']:
        for name in ('paid','free'):
            if not ends[p[name]] and ends[sense(p,name)]:
                return [k for k in (p[name],sense(p,name)) if k not in present]
    return []


def evidence(probes,ends):
    facts,timeline=[],[]
    for p in probes['sensors']:
        k = p['parent'].upper()
        paid, free = ends[p['paid']], ends[p['free']]
        x,y = ends[sense(p,'paid')], ends[sense(p,'free')]
        if bool(x)==bool(paid) and bool(y)==bool(free):
            conclusion='Survival tracked the actual balance in both swaps.'
        elif bool(x)==bool(free) and bool(y)==bool(paid):
            conclusion='Survival tracked the substituted reading in both swaps.'
        else:
            conclusion='The two swaps did not isolate a single explanation.'
        facts.append(f"Parent {k} paid in {p['paid']} and did not pay in {p['free']}. Swapping only the first stored balance changed the endpoints from {paid} to {x} and {free} to {y}. {conclusion}")
    for m in probes['matings']:
        probe = ends[block(m)]
        control = ends[block(m,True)]
        k = m['parent'].upper()
        base = m['base']
        result = ('Only the targeted exclusion restored survival.' if probe and not control else
                  'The adjacent exclusion also preserved survival.' if probe else
                  'Preventing this mating did not restore survival.')
        facts.append(f"On the extinct {base} branch, blocking parent {k} from mating just at tick {m['tick']:,} left {probe} agents, versus {control} at the adjacent control tick {m['control']:,}. {result}")
        timeline.append(dict(tick=m['tick'],text=f"On {base}, parent {k} mated with {m['mate']} and produced {m['child']}. The investigator tested that tick separately."))
    return facts,timeline
