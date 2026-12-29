"""Post hoc upper limits on challenge work from possible development reuse."""
import json
from pathlib import Path

from .. import study as s

HERE = Path(__file__).parent
v, check = s.v, s.check
PANELS = dict(reading='C LC WC', intersection='B XB LB C XF F',
              overlap='B LB XB C LC WC RC XC XF F',
              combined='C LC WC RC XC B LB XB F LF XF WF RF')


def evidence():
    data = v.verify()
    logical, savings = {}, {}
    check(len({a for a, _ in v.keys(38)}) == 38, 'repeated development key')
    check(len({r['engine_sha256'] for p,r in data.values()
               if p['founders'] in (38, 792) and r['state'] == 'completed'}) == 1, 'mixed engines')
    for name, labels in PANELS.items():
        p, record = data[name]
        check(p['founders'] == 38 and record['state'] == 'completed'
              and set(v.check_plan(p).values()) == {s.keys[k] for k in labels.split()},
              'pilot panel mismatch')
        work = record['performance']
        logical[name] = work['logical_world_ticks']
        savings[name] = logical[name] - work['physical_world_ticks']
    pilot = s.pilot.pilot(data)[0]
    full = s.project(*s.blocks.collect(data, 792))
    return pilot, full, logical, savings


def derive(pilot, logical, savings):
    """Use only the two indicated necessary reuse inequalities. Never impose equality."""
    entrants = pilot.entry
    minimum = {k:entrants[rule[0]] + s.CAP*pilot.alive[rule] for k, rule in s.keys.items()}
    copy_low = (savings['reading']+1)//2
    copy_room = logical['reading'] - 3*copy_low - sum(minimum[k] for k in ('C','LC','WC'))

    # J = T_LC + T_WC + T_RC + T_XC. Each T includes copy development.
    j = logical['overlap'] - logical['intersection']
    copy_high = (j-sum(minimum[k] for k in ('LC','WC','RC','XC')))//4
    fresh_low = entrants[2]*v.PREFIX + pilot.size-entrants[2]
    check(copy_low <= copy_high, 'inconsistent copy development')
    # 3D_B + 2D_F + T_C >= (3 savings_O + D_F)/2 - 4D_C
    #                           + min_RC + min_XC - (J - logical_reading).
    floor = ((3*savings['overlap']+fresh_low+1)//2 - 4*copy_high
             + minimum['RC']+minimum['XC'] - (j-logical['reading']))
    room = logical['intersection'] - floor - sum(minimum[k] for k in ('B','LB','XB','F','XF'))
    check(min(room, copy_room) >= 0, 'negative challenge slack')

    # LF is absent from intersection. Leave its upper limit at the full horizon.
    ranges = {}
    for key in 'BCF':
        left, right = minimum[key], minimum['L'+key]
        ceiling = entrants[s.keys[key][0]]*v.CHALLENGE
        left_max = min(ceiling, left + (copy_room if key == 'C' else room))
        right_max = ceiling if key == 'F' else min(ceiling, right + (copy_room if key == 'C' else room))
        ranges[key] = [left-right_max, left_max-right]
    return dict(copy_development=[copy_low, copy_high], fresh_development_floor=fresh_low,
                copy_slack=copy_room, intersection_floor=floor, other_slack=room), ranges


def interval(row, limits):
    low, high = limits
    base_low, base_high = row['feasible_ticks']
    low, high = max(low, base_low), min(high, base_high)
    check(low <= high, 'empty duration range')
    left = row['ordinary'] - row['both']
    right = row['substituted'] - row['both']
    cap = s.CAP*row['failed_both']
    joint = [max(-cap, low - s.CAP*left), min(cap, high + s.CAP*right)]
    check(joint[0] <= joint[1], 'empty paired-failure range')
    return dict(ticks=[low, high], failed_both_ticks=joint)


def report(inputs=None):
    pilot, full, logical, savings = evidence() if inputs is None else inputs
    details, ranges = derive(pilot, logical, savings)
    start = s.project(pilot, {})
    first = s.account(*start)['modes']
    rest = s.account(*s.subtract(full, start))['modes']
    total = s.account(*full)['modes']
    modes = {}
    for k in 'BCF':
        ticks = total[k]['ticks']
        def paired(bounds):
            a = interval(first[k], bounds)
            lo, hi = a['ticks']
            b = interval(rest[k], [ticks-hi, ticks-lo])
            x, y = b['ticks']
            return dict(first38=interval(first[k], [ticks-y, ticks-x]), next754=b)
        modes[k] = dict(total792=ticks, margins=paired(first[k]['feasible_ticks']),
                        with_reuse=paired(ranges[k]))
    return dict(post_hoc=True, logical=logical, savings=savings, derivation=details, modes=modes)


if __name__ == '__main__':
    check(report() == v.read(HERE/'results.json'), 'pilot bounds drift')
    print('Exploratory pilot bounds matched.')
