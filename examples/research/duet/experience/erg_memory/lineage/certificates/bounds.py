"""Verify ten-way identification bounds with integer arithmetic alone."""
from itertools import combinations
import json
from math import gcd
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if __package__ and __package__.count(".") >= 2:
    from ...exchange import stability as s
else:
    sys.path.insert(0, str(HERE.parents[2]))
    from erg_memory.exchange import stability as s

check = s.check
FILE = HERE / "certificates.json"
CODES = ("B", "C", "F", "XB", "XC", "XF", "WC", "RC", "WF", "RF")
CONDITIONS = s.SIX + ((1, 0, 1), (1, 0, 2), (2, 0, 1), (2, 0, 2))
PAIRS = tuple(combinations(CODES, 2))
PATTERNS = tuple(tuple((mask >> i) & 1 for i in range(len(CODES))) for mask in range(1024))
COLUMNS = tuple((1, *bits, *(i*j for i, j in combinations(bits, 2))) for bits in PATTERNS)
ROWS = tuple(zip(*COLUMNS, strict=True))


def measures(bits):
    z = dict(zip(CODES, bits, strict=True))
    out = dict(any_success=any(bits), all_ten=all(bits))
    for rule, other in (("C", "F"), ("F", "C")):
        robust = all(z[t+rule] and not z[t+other] for t in ("", "W", "R", "X"))
        out["robust_"+rule] = robust
        out["robust_"+rule+"_no_blank"] = robust and not (z["B"] or z["XB"])
        out[rule+"_X_without_WR"] = z["X"+rule] and not (z["W"+rule] or z["R"+rule])
        for u, v in combinations("WRX", 2):
            prefix = rule+"_"+u+v
            out[prefix+"_losses"] = z[rule] and not (z[u+rule] or z[v+rule])
            out[prefix+"_gains"] = not z[rule] and z[u+rule] and z[v+rule]
    for suffix in ("", "_no_blank"):
        out["robust_C_minus_F"+suffix] = out["robust_C"+suffix] - out["robust_F"+suffix]
    for t in "WRX":
        c, f = z["C"]-z[t+"C"], z["F"]-z[t+"F"]
        out[t+"_losses"] = c == f == 1
        out[t+"_gains"] = c == f == -1
        out[t+"_C_loses_F_gains"] = c == 1 and f == -1
        out[t+"_C_gains_F_loses"] = c == -1 and f == 1
        out[t+"_same"] = c*f == 1
        out[t+"_opposite"] = c*f == -1
        out[t+"_both"] = abs(c*f)
        out[t+"_signed"] = c*f
    return {name: int(value) for name, value in out.items()}


EVENTS = tuple(map(measures, PATTERNS))
OBJECTIVES = {name: tuple(row[name] for row in EVENTS) for name in EVENTS[0]}


def integers(values, n):
    check(isinstance(values, (tuple, list)) and len(values) == n
          and all(type(x) is int for x in values), f"expected {n} integers")


def validate(inputs):
    integers(inputs, len(ROWS))
    n = inputs[0]
    singles = dict(zip(CODES, inputs[1:11], strict=True))
    check(n > 0 and all(0 <= x <= n for x in singles.values()), "invalid survival count")
    for (a, b), joint in zip(PAIRS, inputs[11:], strict=True):
        x, y = singles[a], singles[b]
        check(max(0, x+y-n) <= joint <= min(x, y), f"invalid intersection {a}, {b}")


def margins(size, codes, singles, intersections):
    """Use the supplied code order for singles and combinations(codes, 2) for joints."""
    codes = tuple(codes)
    check(len(codes) == len(CODES) and set(codes) == set(CODES), "condition codes")
    integers(singles, len(CODES))
    integers(intersections, len(PAIRS))
    alive = dict(zip(codes, singles, strict=True))
    shared = dict(zip(map(frozenset, combinations(codes, 2)), intersections, strict=True))
    inputs = (size, *(alive[k] for k in CODES), *(shared[frozenset(p)] for p in PAIRS))
    validate(inputs)
    return inputs


def observed(cohort):
    singles = [cohort.alive.get(k) for k in CONDITIONS]
    check(None not in singles, "incomplete ten-way single counts")
    joints = [cohort.intersection(a, b) for a, b in combinations(CONDITIONS, 2)]
    missing = [f"{a}/{b}" for (a, b), v in zip(PAIRS, joints, strict=True) if v is None]
    check(not missing, "missing ten-way intersections " + ", ".join(missing))
    return margins(cohort.size, CODES, singles, joints)


def published():
    return observed(s.load(s.a.v.verify()))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def endpoint(record, inputs, objective, direction):
    """Bound direction*objective from below, then restore the original sign."""
    validate(inputs)
    check(type(direction) is int and direction in (-1, 1), "direction")
    check(isinstance(record, dict) and set(record) == {"weights", "scale", "witness"},
          "endpoint fields")
    weights, scale, witness = (record[k] for k in ("weights", "scale", "witness"))
    integers(weights, len(inputs))
    check(type(scale) is int and scale > 0 and gcd(scale, *weights) == 1, "scale")
    check(isinstance(witness, list), "witness")
    previous = -1
    for item in witness:
        integers(item, 2)
        mask, count = item
        check(previous < mask < len(PATTERNS) and count > 0, "invalid sparse witness")
        previous = mask
    totals = tuple(sum(row[i]*n for i, n in witness) for row in ROWS)
    check(totals == tuple(inputs), "witness does not reproduce observations")
    check(all(dot(weights, col) <= scale*direction*value
              for col, value in zip(COLUMNS, objective, strict=True)), "invalid bound")
    bound = -((-dot(weights, inputs)) // scale)
    attained = direction * sum(objective[i]*n for i, n in witness)
    check(bound <= attained, "inconsistent endpoint")
    return direction*bound, direction*attained


def verify(records, inputs):
    check(isinstance(records, dict) and set(records) == set(OBJECTIVES), "objective names")
    output = {}
    for name, objective in OBJECTIVES.items():
        pair = records[name]
        check(isinstance(pair, dict) and set(pair) == {"lower", "upper"}, "endpoint names")
        lo, a = endpoint(pair["lower"], inputs, objective, 1)
        hi, b = endpoint(pair["upper"], inputs, objective, -1)
        check(a <= b, "witness order")
        output[name] = dict(bounds=[lo, hi], attained=[a, b], sharp=(lo == a and hi == b))
    return output


def saved(inputs, path=FILE):
    data = s.a.v.read(path)
    check(isinstance(data, dict) and set(data) == {"codes", "margins", "certificates"},
          "certificate file fields")
    validate(data["margins"])
    check(data["codes"] == list(CODES) and data["margins"] == list(inputs),
          "changed code order or observations")
    return verify(data["certificates"], inputs)


if __name__ == "__main__":
    print(json.dumps(saved(published()), sort_keys=True, indent=2))
