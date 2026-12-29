"""Optional certificate search. Requires SciPy only during the search."""
import argparse
from fractions import Fraction
from math import lcm
import json

if __package__:
    from . import bounds as b
else:
    import bounds as b


def certificate(margins, objective, direction):
    from scipy.optimize import linprog, milp, LinearConstraint
    matrix = list(zip(*b.COLUMNS,strict=True))
    costs = [direction*k for k in objective]
    lp = linprog(costs, A_eq=matrix, b_eq=margins, method='highs')
    b.check(lp.success, 'no linear relaxation')
    weights = [Fraction(float(x)).limit_denominator(10000) for x in lp.eqlin.marginals]
    scale = lcm(*(x.denominator for x in weights))
    # Search output is untrusted until exact verification on all 64 patterns.
    if all(abs(float(x)-round(float(x)))<1e-8 for x in lp.x):
        solution = lp.x
    else:
        integer = milp(costs, integrality=1, constraints=LinearConstraint(matrix, margins, margins),
                       options={'mip_rel_gap':0, 'time_limit':30})
        b.check(integer.success,'no integer witness')
        solution = integer.x
    proof = dict(weights=[int(x*scale) for x in weights], scale=scale,
                 witness=[round(float(x)) for x in solution])
    b.endpoint(proof,margins,objective,direction)
    return proof


def solve(margins):
    records = {name:dict(lower=certificate(margins,v,1), upper=certificate(margins,v,-1))
               for name,v in b.OBJECTIVES.items()}
    b.verify(records,margins)
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true',help='create absent certificate file')
    args = cli.parse_args()
    inputs = b.observed(b.s.load(b.s.a.v.verify()))
    records = solve(inputs)
    if args.record:
        with (b.HERE/'certificates.json').open('x') as out:
            out.write(json.dumps(dict(margins=inputs,certificates=records),
                                 sort_keys=True,separators=(',',':'))+'\n')
    print(json.dumps(b.verify(records,inputs),sort_keys=True,indent=2))
