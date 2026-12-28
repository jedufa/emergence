"""Fixed decisions for the first release of the birth investigator."""
from hunt.policy import draw, nominate
from prospect.sim import require

UNTIL = 3000
SCREEN = ('sham', 'reserve', 'cancel', 'extra')
CORE = (*SCREEN, 'escrow', 'refund')
PAY = ('pay_a', 'pay_b', 'refund_a', 'refund_b')
ROUTES = ('no_mating', 'rest', 'no_mating_a', 'no_mating_b')
FACTORIAL = (*CORE, *PAY)
PER_ORIGIN = 1 + 4*(len(FACTORIAL) + 2*len(ROUTES) + 8 + 4*(len(CORE)+4))
FAMILY = dict(no_mating='child',rest='child',no_mating_a='a',no_mating_b='b')


def plan(first, starts, index, limit, historical=False):
    require(all(type(v) is int for v in (first,starts,index,limit)) and type(historical) is bool,
            'arguments must be integers and an explicit historical flag')
    require(0 <= first and 1 <= starts <= 10000 and first+starts <= 100000,
            'invalid origin range')
    require(1 <= limit <= 256 and 0 <= index <= 999, 'invalid capacity or field block')
    return dict(first=first, starts=starts, index=index, limit=limit,
                historical=historical, version=1)


def fields(index):
    return [3700000001+65537*(index*4+i) for i in range(4)]


def select(rows, limit):
    pool = sorted((r for r in rows if r['living'] and r['end']), key=lambda r: draw(r['seed']))
    miss = [r for r in pool if not r['forecast']][:1]
    return [r['seed'] for r in (miss+[r for r in pool if r not in miss])[:limit]]


def targets(seed, trace):
    available = [b for b in trace['births'] if trace['frames'][b['tick']]['living'] < 512]
    chosen = nominate(seed, trace['births'], trace['frames'])
    other = [b for b in available if not b['pedigree'] and b not in chosen.values()]
    if other:
        chosen['pedigree'] = min(other, key=lambda b: draw('pedigree', seed, b['uid']))
    return len(available), chosen


def hit(ends):
    return any(bool(ends[k]) != bool(ends['sham']) for k in SCREEN)


def stable(ends):
    return bool(ends['sham'] and ends['extra'] and not ends['cancel'] and not ends['reserve'])


def match(ends, other):
    return all(bool(other[k]) == bool(ends[k]) for k in CORE)


def narrow(ends, sham):
    """Test a dated event only when its longer intervention changed survival."""
    exact = []
    event = sham['target']
    for op in ROUTES:
        if bool(ends[op]) == bool(ends['sham']):
            continue
        if op == 'rest':
            t = next((r['tick'] for r in sham['local'] if r['uid']==event['uid']
                      and r['tick']>event['tick'] and r['action']>0), None)
        else:
            m = sham['family'][FAMILY[op]]['first_mating']
            t = m['tick'] if m else None
        if t and event['tick'] < t <= 14400:
            exact.append(f'{op}_at_{t}')
    return tuple(exact)


def probes(ends):
    """Up to two conditional probes, in addition to the six common external tests."""
    picked = []
    for op in ROUTES:
        picked.extend(key for key in ends if key.startswith(op+'_at_') and not ends[key])
    for op in (*ROUTES, 'refund_a', 'refund_b', 'pay_a', 'pay_b'):
        baseline = 'escrow' if op.startswith('pay_') else 'sham'
        if bool(ends[op]) != bool(ends[baseline]):
            picked.append(op)
    return list(dict.fromkeys(picked))[:2]


def rank(c):
    return (0 if c['stable'] else 1 if c['hit'] else 2,
            -sum(x['match'] for x in c['repeats']), int(bool(c['event']['pedigree'])),
            c['seed'], c['event']['uid'])
