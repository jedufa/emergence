"""Exact strict affine separator or an integer certificate that none exists."""
from fractions import Fraction
from math import gcd, lcm

from ...reversal.census import check


def primitive(q):
    scale = lcm(*(x.denominator for x in q))
    nums = [int(x*scale) for x in q]
    divisor = gcd(*nums)
    check(divisor > 0, 'zero certificate')
    return tuple(n//divisor for n in nums)


def evaluate(plane, state):
    return sum(a*x for a, x in zip(plane[:-1], state, strict=True)) + plane[-1]


def verify(points, labels, kind, witness):
    """Integer-only verifier. No simplex state is used here."""
    check(all(type(v) is int for v in witness), 'non-integer witness')
    if kind == 'plane':
        for point, label in zip(points, labels, strict=True):
            check(label*evaluate(witness, point) > 0, 'nonseparating plane')
    else:
        check(kind == 'cancellation' and len(witness) == len(labels) and min(witness) >= 0
              and max(witness) > 0, 'invalid cancellation')
        # The two weighted class totals, including their masses, must agree exactly.
        for coordinate in (*zip(*points, strict=True), (1,)*len(points)):
            sides = [sum(w*x for w, x, t in zip(witness, coordinate, labels, strict=True) if t == y)
                     for y in (-1, 1)]
            check(sides[0] == sides[1], 'uncancelled coordinate')


def solve(points, labels):
    """Maximize minus the sum of artificial variables. Use Bland's pivot rules."""
    check(points and len(points) == len(labels) and set(labels) == {-1, 1}
          and len({len(p) for p in points}) == 1, 'sample format')
    # A column is (y*x, y, 1). Seek a convex combination equal to (0,...,0,1).
    n, m = len(points), len(points[0])+2
    cols = [tuple(y*x for x in p)+(y,1) for p, y in zip(points, labels, strict=True)]
    tableau = [[Fraction(col[i]) for col in cols] + [Fraction(i == j) for j in range(m)]
               + [Fraction(i == m-1)] for i in range(m)]
    basis = list(range(n, n+m))
    while True:
        # Basic costs are -1 on artificial columns and zero elsewhere.
        artificials = [row for row, name in zip(tableau, basis) if name >= n]
        enter = next((j for j in range(n+m)
                      if sum(r[j] for r in artificials) > int(j >= n)), None)
        if enter is None:
            break
        _, _, i = min((row[-1]/row[enter], basis[i], i) for i, row in enumerate(tableau)
                      if row[enter] > 0)
        pivot = tableau[i][enter]
        row = tableau[i] = [v/pivot for v in tableau[i]]
        basis[i] = enter
        for k, other in enumerate(tableau):
            if k != i and other[enter]:
                scale = other[enter]
                tableau[k] = [a-scale*b for a, b in zip(other, row, strict=True)]
    if not sum(row[-1] for row in artificials):
        weights = [Fraction(0)]*n
        for name, row in zip(basis, tableau, strict=True):
            if name < n:
                weights[name] = row[-1]
        answer = 'cancellation', primitive(weights)
    else:
        # The optimal dual vector is c_B B^-1. Its final coordinate is negative.
        # The others therefore have strictly positive dot product with every (y*x,y).
        answer = 'plane', primitive([-sum(row[j] for row in artificials)
                                     for j in range(n, n+m-1)])
    verify(points, labels, *answer)
    return answer


def scalar(points, labels):
    """First separating row, either orientation, midpoint in doubled units."""
    for j, values in enumerate(zip(*points, strict=True)):
        for orient in (1, -1):
            high = min(orient*x for x, y in zip(values, labels, strict=True) if y == 1)
            low = max(orient*x for x, y in zip(values, labels, strict=True) if y == -1)
            if high > low:
                plane = [0]*len(points[0]) + [-high-low]
                plane[j] = 2*orient
                verify(points, labels, 'plane', plane)
                return tuple(plane)
    return None
