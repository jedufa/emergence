"""Find ten-way bounds with SciPy, then verify every certificate independently."""
import argparse
from fractions import Fraction
import json
from math import lcm

if __package__:
    from . import bounds as b
else:
    import bounds as b


def certificate(inputs, objective, direction, witnesses=()):
    from scipy.optimize import LinearConstraint, linprog, milp
    costs = [direction*k for k in objective]
    lp = linprog(costs, A_eq=b.ROWS, b_eq=inputs, method="highs")
    b.check(lp.success, "no linear relaxation")
    dual = [Fraction(float(x)).limit_denominator(10000) for x in lp.eqlin.marginals]
    scale = lcm(*(x.denominator for x in dual))
    weights = [int(x*scale) for x in dual]
    target = -((-b.dot(weights, inputs)) // scale)

    def sparse(solution):
        return [[i, n] for i, x in enumerate(solution) if (n := round(float(x)))]

    def score(witness):
        return sum(n*costs[i] for i, n in witness)

    # Reuse an attaining integer example if one already meets the rounded bound.
    witness = next((w for w in witnesses if score(w) == target), None)
    if witness is None:
        if all(abs(float(x)-round(float(x))) < 1e-8 for x in lp.x):
            witness = sparse(lp.x)
        else:
            result = milp(costs, integrality=1, constraints=LinearConstraint(b.ROWS, inputs, inputs),
                          options={"mip_rel_gap": 0, "time_limit": 30})
            # A time limit can leave a gap. Keep the best feasible example available.
            candidates = list(witnesses)
            if result.x is not None:
                candidates.append(sparse(result.x))
            b.check(candidates, "no integer witness")
            witness = min(candidates, key=score)
    proof = dict(weights=weights, scale=scale, witness=witness)
    b.endpoint(proof, inputs, objective, direction)
    return proof


def solve(inputs):
    b.validate(inputs)
    records, witnesses = {}, []
    for name, objective in b.OBJECTIVES.items():
        records[name] = {}
        for key, direction in (("lower", 1), ("upper", -1)):
            proof = certificate(inputs, objective, direction, witnesses)
            records[name][key] = proof
            witnesses.append(proof["witness"])
    b.verify(records, inputs)
    return records


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true", help="create absent certificate file")
    args = cli.parse_args()
    inputs = b.published()
    records = solve(inputs)
    if args.record:
        data = dict(codes=b.CODES, margins=inputs, certificates=records)
        with b.FILE.open("x") as out:
            out.write(json.dumps(data, sort_keys=True, separators=(",", ":"))+"\n")
    print(json.dumps(b.verify(records, inputs), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
