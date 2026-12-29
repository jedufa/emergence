"""Optional SciPy search. Only the exact verifier can accept an endpoint."""
from fractions import Fraction
import json
from math import lcm

from . import certificates as c
from . import model as m


def solve(inputs, new):
    import numpy as np
    from scipy.optimize import LinearConstraint, linprog, milp
    from scipy.sparse import csc_matrix

    A = csc_matrix(np.asarray(m.ROWS))
    tables, proofs = [], {}

    def certificate(name, obj, direction):
        cost = direction * np.asarray(obj)
        lp = linprog(cost, A_eq=A, b_eq=inputs, method='highs')
        m.check(lp.success, 'no linear relaxation')
        ratios = [Fraction(float(x)).limit_denominator(10000) for x in lp.eqlin.marginals]
        scale = lcm(*(x.denominator for x in ratios))
        dual = [[i, int(x*scale)] for i, x in enumerate(ratios) if x]
        bound = -((-sum(inputs[i]*w for i, w in dual)) // scale)
        index = next((i for i, table in enumerate(tables)
                      if sum(cost[j]*n for j, n in table) == bound), None)
        if index is None:
            cols = np.arange(len(cost))
            values = lp.x
            if np.max(np.abs(values - np.rint(values))) > 1e-7:
                # A column more expensive than the remaining slack cannot
                # occur in an integer table meeting the rounded LP bound.
                cols = cols[lp.lower.marginals <= bound - lp.fun + 1e-6]
                result = milp(cost[cols], integrality=1,
                              constraints=LinearConstraint(A[:, cols], inputs, inputs),
                              options={'mip_rel_gap': 0, 'time_limit': 30})
                m.check(result.x is not None, f'no witness for {name} {direction}')
                values = result.x
            table = [[int(j), int(round(x))] for j, x in zip(cols, values, strict=True)
                     if round(x)]
            c.validate_witness(table, inputs)
            index = len(tables)
            tables.append(table)
        cert = dict(scale=scale, dual=dual, table=index)
        c.endpoint(cert, tables, inputs, obj, direction)
        return cert

    for key, objective in m.objectives(inputs).items():
        proofs[key] = [certificate(key, objective, d) for d in (1, -1)]
    doc = dict(codes=list(m.b.CODES), inputs=list(inputs), tables=tables, proofs=proofs,
               exports=[new[k][1]['export_sha256'] for k in m.ORDER])
    c.verify(doc, inputs, new)
    return doc


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('destination', type=Path)
    args = cli.parse_args()
    observed, _, panels, _ = m.observed()
    document = solve(observed, panels)
    with args.destination.open('x') as out:
        out.write(json.dumps(document, sort_keys=True, separators=(',', ':')) + '\n')
